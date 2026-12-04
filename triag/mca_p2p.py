import os

import torch
import torch.nn.functional as F
import numpy as np
import math

from einops import rearrange

from .mca_utils import AttentionBase, AttentionStore

from torchvision.utils import save_image

from .seq_aligner import get_replacement_mapper

from .ptp_utils import get_time_words_attention_alpha, get_word_inds

from .ptp_utils import report_row_sums

MAX_NUM_WORDS = 77


def _infer_spatial_hw(num_tokens, mask=None):
    """
    根据 token 数量和原始 mask 长宽比例推断特征图 H、W。
    例如 N=3480，mask 比例约为 120/29，
    则返回 H=29, W=120，而不是错误的 58×58。
    """
    num_tokens = int(num_tokens)

    if num_tokens <= 0:
        raise ValueError(f"无效 token 数量: {num_tokens}")

    if mask is not None:
        mask_h, mask_w = mask.shape[-2:]
        target_ratio = float(mask_w) / float(mask_h)
    else:
        target_ratio = 1.0

    best_h, best_w = 1, num_tokens
    best_score = float("inf")

    # 遍历因数对，同时考虑横竖两个方向
    for h in range(1, int(math.sqrt(num_tokens)) + 1):
        if num_tokens % h != 0:
            continue

        w = num_tokens // h

        for candidate_h, candidate_w in ((h, w), (w, h)):
            ratio = float(candidate_w) / float(candidate_h)
            score = abs(math.log(ratio / target_ratio))

            if score < best_score:
                best_score = score
                best_h = candidate_h
                best_w = candidate_w

    return best_h, best_w


def _chunked_attention_output(
    q, k, v, scale, bias=None, temperature=1.0, chunk_size=128
):
    """
    分块计算 Attention 输出，不保存完整 N*N 注意力矩阵。
    q/k/v: [heads, N, dim]
    bias: 可广播到 [heads, query_chunk, N] 的加性 mask
    """
    # 诊断：定位空 Query 的来源，不改变正常计算逻辑
    if q.shape[1] == 0:
        import traceback
        stack = traceback.extract_stack(limit=4)

        caller = stack[-2] if len(stack) >= 2 else None
        upstream = stack[-3] if len(stack) >= 3 else None

        raise RuntimeError(
            "\\n[TriAG Empty Query Diagnostic]"
            f"\\nq.shape={tuple(q.shape)}"
            f"\\nk.shape={tuple(k.shape)}"
            f"\\nv.shape={tuple(v.shape)}"
            f"\\nscale={scale}"
            f"\\nattn_batch caller={caller}"
            f"\\nforward caller={upstream}"
        )

    outputs = []
    key_t = k.transpose(1, 2)
    scale = float(scale)

    for start in range(0, q.shape[1], chunk_size):
        end = min(start + chunk_size, q.shape[1])

        q_part = q[:, start:end, :]
        scores = torch.bmm(q_part, key_t)
        scores = scores * scale

        if bias is not None:
            scores = scores + bias

        if temperature != 1.0:
            scores = scores / temperature

        # FP32 softmax 提高数值稳定性，随后转回模型精度
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)

        out_part = torch.bmm(probs, v)
        outputs.append(out_part)

        del scores, probs, q_part

    return torch.cat(outputs, dim=1)



# If you want to visualize it, remember to replace AttentionBase with AttentionStore
class McaControlReplace(AttentionBase):
    MODEL_TYPE = {
        "SD": 16,
        "SDXL": 70
    }

    def __init__(self, prompts, tokenizer, replace_idx, self_replace_steps, cross_replace_steps, equalizer, start_step=4, end_step=50, start_layer=10, end_layer=None, layer_idx=None, step_idx=None, total_steps=50, mask_s=None, mask_t=None, mask_save_dir=None, model_type="SD", attn_store_judge=False, self_attn_reweight=1.1):
        """
        Maske-guided MasaCtrl to alleviate the problem of fore- and background confusion
        Args:
            start_step: the step to start mutual self-attention control
            start_layer: the layer to start mutual self-attention control
            layer_idx: list of the layers to apply mutual self-attention control
            step_idx: list the steps to apply mutual self-attention control
            total_steps: the total number of steps
            mask_s: source mask with shape (h, w)
            mask_t: target mask with same shape as source mask
            mask_save_dir: the path to save the mask image
            model_type: the model type, SD or SDXL
        """
        super().__init__()
        self.mask_s = mask_s    # Mask of the reference anomalous image
        self.mask_t = mask_t    # Mask of the expected anomalous image of the target image
        self.total_steps = total_steps
        self.total_layers = self.MODEL_TYPE.get(model_type, 16)
        self.start_step = start_step
        self.start_layer = start_layer
        self.end_step = end_step
        if end_layer is None:
            self.end_layer = self.total_layers
        else:
            self.end_layer = end_layer
        self.replace_idx = replace_idx
        # self.layer_idx = layer_idx if layer_idx is not None else list(range(start_layer, end_layer))
        self.layer_idx = layer_idx if layer_idx is not None else list(range(start_layer, self.end_layer))
        self.step_idx = step_idx if step_idx is not None else list(range(start_step, end_step))
        if type(self_replace_steps) is float:
            self_replace_steps = 0, self_replace_steps  # self_replace_steps = 0,0.1
        if type(cross_replace_steps) is float:
            cross_replace_steps = 0, cross_replace_steps  # cross_replace_steps = 0,0.8
        self.num_self_replace = int(total_steps * self_replace_steps[0]), int(total_steps * self_replace_steps[1])
        self.num_cross_replace = int(total_steps * cross_replace_steps[0]), int(total_steps * cross_replace_steps[1])
        self.equalizer = equalizer
        # avoid OOM
        self.attn_store_judge = attn_store_judge
        self.memory_efficient_self_attention = not attn_store_judge
        self.self_attn_reweight = self_attn_reweight
        # print("TriAG: ",self.num_self_replace)
        print("DAE attention re-weight timestep: ",self.num_cross_replace)
        print("TriAG at denoising steps: ", self.step_idx)
        print("TriAG at U-Net layers: ", self.layer_idx)
        if mask_save_dir is not None:
            os.makedirs(mask_save_dir, exist_ok=True)
            save_image(self.mask_s.unsqueeze(0).unsqueeze(0), os.path.join(mask_save_dir, "mask_s.png"))
            save_image(self.mask_t.unsqueeze(0).unsqueeze(0), os.path.join(mask_save_dir, "mask_t.png"))
    
    def attn_batch(self, q, k, v, sim, attn, is_cross,
                   place_in_unet, num_heads, **kwargs):
        B = q.shape[0] // num_heads
        H, W = _infer_spatial_hw(q.shape[1], self.mask_t)

        q = rearrange(q, "(b h) n d -> h (b n) d", h=num_heads)
        k_f = rearrange(k, "(b h) n d -> h (b n) d", h=num_heads)
        v_f = rearrange(v, "(b h) n d -> h (b n) d", h=num_heads)

        scale = kwargs.get("scale")

        if kwargs.get("is_mask_attn"):
            k_t = rearrange(
                kwargs.get("k_bg"), "(b h) n d -> h (b n) d",
                h=num_heads
            )
            v_t = rearrange(
                kwargs.get("v_bg"), "(b h) n d -> h (b n) d",
                h=num_heads
            )

            # mask 全部转换为当前 Q 的 dtype 和 device
            mask_t = self.mask_t.to(
                device=q.device, dtype=q.dtype
            )[None, None, ...]

            mask_t = F.adaptive_max_pool2d(
                mask_t, (H, W)
            ).flatten()

            mask_r = self.mask_s.to(
                device=q.device, dtype=q.dtype
            )[None, None, ...]

            mask_r = F.adaptive_max_pool2d(
                mask_r, (H, W)
            ).reshape(-1)

            min_value = torch.finfo(q.dtype).min

            # 前景注意力：只允许关注参考图前景区域
            bias_fg = mask_r.masked_fill(
                mask_r == 0, min_value
            ).view(1, 1, -1)

            # 保留原有前景注意力增强
            bias_fg = bias_fg + (
                mask_r.view(1, 1, -1)
                * math.log(self.self_attn_reweight)
            )

            # 背景注意力：屏蔽目标图前景区域
            bias_bg = mask_t.masked_fill(
                mask_t == 1, min_value
            ).view(1, 1, -1)

            out_fg = _chunked_attention_output(
                q, k_f, v_f, scale,
                bias=bias_fg,
                temperature=0.7,
                chunk_size=128
            )

            out_bg = _chunked_attention_output(
                q, k_t, v_t, scale,
                bias=bias_bg,
                chunk_size=128
            )

            out = torch.cat([out_fg, out_bg], dim=0)

            out = rearrange(
                out, "(h1 h) (b n) d -> (h1 b) n (h d)",
                b=B, h=num_heads
            )
            return out

        # 普通自注意力：分块计算，不生成完整 N*N 矩阵
        out = _chunked_attention_output(
            q, k_f, v_f, scale, chunk_size=128
        )

        out = rearrange(
            out, "(h1 h) (b n) d -> (h1 b) n (h d)",
            b=B, h=num_heads
        )
        return out

    def attn_batch2(self, q_bg, k_bg, q_fg, k_fg,
                    v_bg, v_fg, num_heads, **kwargs):
        """
        分块执行前景和背景之间的注意力计算。
        """
        B = q_bg.shape[0] // num_heads
        H, W = _infer_spatial_hw(q_bg.shape[1], self.mask_t)

        q_bg = rearrange(
            q_bg, "(b h) n d -> h (b n) d", h=num_heads
        )
        k_bg = rearrange(
            k_bg, "(b h) n d -> h (b n) d", h=num_heads
        )
        q_fg = rearrange(
            q_fg, "(b h) n d -> h (b n) d", h=num_heads
        )
        k_fg = rearrange(
            k_fg, "(b h) n d -> h (b n) d", h=num_heads
        )
        v_bg = rearrange(
            v_bg, "(b h) n d -> h (b n) d", h=num_heads
        )
        v_fg = rearrange(
            v_fg, "(b h) n d -> h (b n) d", h=num_heads
        )

        mask_t = self.mask_t.to(
            device=q_bg.device, dtype=q_bg.dtype
        )[None, None, ...]
        mask_t = F.adaptive_max_pool2d(
            mask_t, (H, W)
        ).flatten()

        mask_r = self.mask_s.to(
            device=q_fg.device, dtype=q_fg.dtype
        )[None, None, ...]
        mask_r = F.adaptive_max_pool2d(
            mask_r, (H, W)
        ).flatten()

        min_value = torch.finfo(q_bg.dtype).min

        bias_fg = mask_r.masked_fill(
            mask_r == 0, min_value
        ).view(1, 1, -1)

        bias_bg = mask_t.masked_fill(
            mask_t == 1, min_value
        ).view(1, 1, -1)

        out_fg = _chunked_attention_output(
            q_fg, k_fg, v_fg,
            kwargs.get("scale"),
            bias=bias_fg,
            chunk_size=128
        )

        out_bg = _chunked_attention_output(
            q_bg, k_bg, v_bg,
            kwargs.get("scale"),
            bias=bias_bg,
            chunk_size=128
        )

        out = torch.cat([out_fg, out_bg], dim=0)

        out = rearrange(
            out, "(h1 h) (b n) d -> (h1 b) n (h d)",
            b=B, h=num_heads
        )
        return out

    def forward(self, q, k, v, sim, attn, is_cross, place_in_unet, num_heads, **kwargs):
        """
        Attention forward function
        """
        B = q.shape[0] // num_heads // 2
        H, W = _infer_spatial_hw(q.shape[1], self.mask_t)
        
        if is_cross:
            # # amplifies attention to anomalous words.
            # if self.num_cross_replace[0] <= self.cur_step < self.num_cross_replace[1]:
            #     attnu, attnc = attn.chunk(2)
            #     attnc[None, -num_heads:, :, :] = attnc[None, -num_heads:, :, :] * self.equalizer[:, None, None, :]
            #     attn = torch.cat([attnu, attnc], dim=0)
            
            # Amplification is performed only within the set step range and mask area.
            if self.num_cross_replace[0] <= self.cur_step < self.num_cross_replace[1]:
                attnu, attnc = attn.chunk(2, dim=0)
                BH, N, T = attnc.shape
                Hh = num_heads
                B  = BH // Hh            # 3
                block = attnc[-Hh:]      # [H, N, T] == [8, N, T]
                # 2) Column Gain (Amplify only the required tokens; other columns = 1)
                eq = self.equalizer.to(attn.device).to(attn.dtype)   
                eq = eq.view(1, 1, T)
                # 3) Gate mask_s
                gate_h, gate_w = _infer_spatial_hw(N, self.mask_t)
                gate = F.adaptive_max_pool2d(
                    self.mask_t[None, None].float().to(attn.device),
                    (gate_h, gate_w)
                )     # [1,1,r,r]
                gate = gate.view(1, N, 1)

                # Gate 与 Attention 保持相同的数据类型，避免 FP32/FP16 混用
                gate = gate.to(dtype=attn.dtype)

                gain = 1.0 + gate * (eq - 1.0)
                block = block * gain
                block = block / block.sum(-1, keepdim=True).clamp_min(1e-6)

                # 使用非原地拼接，避免修改 chunk 产生的 view
                attnc = torch.cat([attnc[:-Hh], block], dim=0)
                attn = torch.cat([attnu, attnc], dim=0)

            return super().forward(q, k, v, sim, attn, is_cross, place_in_unet, num_heads, **kwargs)

        elif self.num_self_replace[0] <= self.cur_step < self.num_self_replace[1]:
            # ours
            # text_embeddings = torch.cat([unconditional_embeddings, text_embeddings]
            qu, qc = q.chunk(2)
            ku, kc = k.chunk(2)
            vu, vc = v.chunk(2)

            if attn is None:
                attnu = attnc = None
            else:
                attnu, attnc = attn.chunk(2)

            out_u_source = self.attn_batch(qu[:num_heads], ku[:num_heads], vu[:num_heads], (sim[:num_heads] if sim is not None else None), attnu, is_cross, place_in_unet, num_heads, **kwargs)
            out_u_condition = self.attn_batch(qu[num_heads:2*num_heads], ku[num_heads:2*num_heads], vu[num_heads:2*num_heads], (sim[num_heads:2*num_heads] if sim is not None else None), attnu, is_cross, place_in_unet, num_heads, **kwargs)
            # source-normal; condition-anomaly
            out_c_source = self.attn_batch(qc[:num_heads], kc[:num_heads], vc[:num_heads], (sim[:num_heads] if sim is not None else None), attnc, is_cross, place_in_unet, num_heads, **kwargs)
            out_c_condition = self.attn_batch(qc[num_heads:2*num_heads], kc[num_heads:2*num_heads], vc[num_heads:2*num_heads], (sim[num_heads:2*num_heads] if sim is not None else None), attnc, is_cross, place_in_unet, num_heads, **kwargs)

            out_u_target = self.attn_batch2(qu[:num_heads], ku[:num_heads], qu[num_heads:2*num_heads], ku[num_heads:2*num_heads], vu[:num_heads], vu[num_heads:2*num_heads], num_heads, **kwargs)
            out_c_target = self.attn_batch2(qc[:num_heads], kc[:num_heads], qc[num_heads:2*num_heads], kc[num_heads:2*num_heads], vc[:num_heads], vc[num_heads:2*num_heads], num_heads, **kwargs)
            
            if self.mask_s is not None and self.mask_t is not None:
                out_u_target_fg, out_u_target_bg = out_u_target.chunk(2, 0)
                out_c_target_fg, out_c_target_bg = out_c_target.chunk(2, 0)

                mask = self.mask_t.to(
                    device=out_u_target_fg.device,
                    dtype=out_u_target_fg.dtype
                )[None, None, ...]
                mask = F.adaptive_max_pool2d(
                    mask, (H, W)
                )
                mask = mask.reshape(-1, 1)
                # mask_r = self.mask_s.to(q.dtype).to(q.device)[None, None, ...]     # [1,1,512,512]
                # mask_r = F.adaptive_max_pool2d(mask_r, (H, W))                          # [1,1,H,W]
                out_u_target = out_u_target_fg * mask + out_u_target_bg * (1 - mask)
                out_c_target = out_c_target_fg * mask + out_c_target_bg * (1 - mask)

            out = torch.cat([out_u_source, out_u_condition, out_u_target, out_c_source, out_c_condition, out_c_target], dim=0)

            return out

        elif self.cur_step in self.step_idx and self.cur_att_layer // 2 in self.layer_idx:
            # print(self.layer_idx) [9, 10, 11, 12, 13, 14, 15]  print(self.step_idx) [4-49]
            # 这个是处理self-attention后几层的，就不跟正常的一样进入attention_store里处理，所以没存到
            if self.attn_store_judge:
                # 我再加个进入attention_store的处理，仅作存储Q\K\V
                super().storage_QKV(q, k, v, sim, attn, is_cross, place_in_unet, num_heads)
            
            qu, qc = q.chunk(2)
            ku, kc = k.chunk(2)
            vu, vc = v.chunk(2)
            if attn is None:
                attnu = attnc = None
            else:
                attnu, attnc = attn.chunk(2)

            out_u_source = self.attn_batch(qu[:num_heads], ku[:num_heads], vu[:num_heads], (sim[:num_heads] if sim is not None else None), attnu, is_cross, place_in_unet, num_heads, **kwargs)
            out_u_condition = self.attn_batch(qu[num_heads:2*num_heads], ku[num_heads:2*num_heads], vu[num_heads:2*num_heads], (sim[num_heads:2*num_heads] if sim is not None else None), attnu, is_cross, place_in_unet, num_heads, **kwargs)
            out_u_target = self.attn_batch(qu[-num_heads:], ku[num_heads:2*num_heads], vu[num_heads:2*num_heads], (sim[num_heads:2*num_heads] if sim is not None else None), attnu, is_cross, place_in_unet, num_heads, is_mask_attn=True, k_bg=ku[:num_heads], v_bg=vu[:num_heads], is_mask_attn_reweight=True, **kwargs)

            out_c_source = self.attn_batch(qc[:num_heads], kc[:num_heads], vc[:num_heads], (sim[:num_heads] if sim is not None else None), attnc, is_cross, place_in_unet, num_heads, **kwargs)
            out_c_condition = self.attn_batch(qc[num_heads:2*num_heads], kc[num_heads:2*num_heads], vc[num_heads:2*num_heads], (sim[num_heads:2*num_heads] if sim is not None else None), attnc, is_cross, place_in_unet, num_heads, **kwargs)
            out_c_target = self.attn_batch(qc[-num_heads:], kc[num_heads:2*num_heads], vc[num_heads:2*num_heads], (sim[num_heads:2*num_heads] if sim is not None else None), attnc, is_cross, place_in_unet, num_heads, is_mask_attn=True, k_bg=kc[:num_heads], v_bg=vc[:num_heads], is_mask_attn_reweight=True, **kwargs)

            if self.mask_s is not None and self.mask_t is not None:
                out_u_target_fg, out_u_target_bg = out_u_target.chunk(2, 0)
                out_c_target_fg, out_c_target_bg = out_c_target.chunk(2, 0)

                mask = self.mask_t.to(out_c_target.dtype).to(out_c_target.device)[None, None, ...]   # [1,1,512,512]
                mask = F.adaptive_max_pool2d(mask, (H, W))                     # [1,1,H,W]
                mask = mask.view(-1, 1)

                out_u_target = out_u_target_fg * mask + out_u_target_bg * (1 - mask)
                out_c_target = out_c_target_fg * mask + out_c_target_bg * (1 - mask)

                # out_u_target = out_u_target_fg + out_u_target_bg
                # out_c_target = out_c_target_fg + out_c_target_bg

            out = torch.cat([out_u_source, out_u_condition, out_u_target, out_c_source, out_c_condition, out_c_target], dim=0)

            return out

        else:
            if attn is None:
                # 不保存完整注意力矩阵，直接使用 PyTorch SDPA
                out = F.scaled_dot_product_attention(
                    q.unsqueeze(1),
                    k.unsqueeze(1),
                    v.unsqueeze(1),
                    dropout_p=0.0,
                    scale=kwargs.get("scale")
                ).squeeze(1)

                out = rearrange(
                    out, "(b h) n d -> b n (h d)",
                    h=num_heads
                )
                return out

            return super().forward(
                q, k, v, sim, attn,
                is_cross, place_in_unet, num_heads, **kwargs
            )

    def replace_self_attention(self, attn_base, att_replace):
        if att_replace.shape[2] <= 32 ** 2:
            return attn_base
        else:
            return att_replace
        