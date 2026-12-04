import os
from typing import Optional, Tuple

import gradio as gr
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from diffusers import DDIMScheduler

from triag.diffuser_utils import LocalBlend, McaPipeline_Replace
from triag.mca_p2p import McaControlReplace
from triag.mca_utils import regiter_attention_editor_diffusers
from triag.ptp_utils import get_equalizer, MVTecBankSimple

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 改成本地路径
MODEL_PATH = os.environ.get("SD_MODEL_PATH", "/data1/Shared/Models/stable-diffusion-v1-5")
NUM_INFERENCE_STEPS = 20
GUIDANCE_SCALE = 7.5
START_STEP = 4
END_STEP = NUM_INFERENCE_STEPS
NEGATIVE_PROMPT = (
    "over-exposure, under-exposure, saturated, duplicate, out of frame, "
    "lowres, cropped, worst quality, low quality, jpeg artifacts, morbid, "
    "ugly, bad anatomy, bad proportions, "
    "intact, flawless, pristine, clean, perfect condition"
)


def _ensure_model_path() -> None:
    if not os.path.isdir(MODEL_PATH):
        raise FileNotFoundError(
            f"Model path '{MODEL_PATH}' not found. Set SD_MODEL_PATH to your Stable Diffusion v1-5 directory."
        )


def _maybe_load_image(path: Optional[str], mode: Optional[str] = None) -> Optional[Image.Image]:
    if not path:
        return None
    if not os.path.exists(path):
        return None
    img = Image.open(path)
    if mode:
        img = img.convert(mode)
    return img


def load_pipeline() -> McaPipeline_Replace:
    _ensure_model_path()
    scheduler = DDIMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        set_alpha_to_one=False,
    )
    dtype = torch.float16  # use float32 to avoid dtype mismatches in custom attention
    pipe = McaPipeline_Replace.from_pretrained(
        MODEL_PATH, scheduler=scheduler, safety_checker=None, torch_dtype=dtype
    )
    pipe = pipe.to(DEVICE)
    pipe.enable_attention_slicing("max")
    pipe.enable_vae_slicing()
    return pipe


sd_model = load_pipeline()
tokenizer = sd_model.tokenizer
MODEL_DTYPE = sd_model.unet.dtype

# TODO: 替换为你自己的示例数据路径和提示词
EXAMPLES = [
    {
        "normal": "data/000.png",               # 正常图路径
        "reference": "data/anomaly/000.png",    # 参考异常图路径
        "normal_mask": "./data/0.jpg",          # 正常图 mask 路径
        "reference_mask": "data/anomaly/000_mask.png",  # 参考图 mask 路径
        "prompt": "a photo of a hazelnut with a crack",
        "focus_word": "crack",
        "ref_prompt": "",
        "src_prompt": "",
    },
    {
        "normal": "data/001.png",               # 正常图路径
        "reference": "data/anomaly/001.png",    # 参考异常图路径
        "normal_mask": "./data/1.jpg",         # 正常图 mask 路径
        "reference_mask": "data/anomaly/001_mask.png",  # 参考图 mask 路径
        "prompt": "a photo of a bottle with contamination",
        "focus_word": "contamination",
        "ref_prompt": "",
        "src_prompt": "",
    },
    {
        "normal": "data/002.png",               # 正常图路径
        "reference": "data/anomaly/002.png",    # 参考异常图路径
        "normal_mask": "./data/2.jpg",         # 正常图 mask 路径
        "reference_mask": "data/anomaly/002_mask.png",  # 参考图 mask 路径
        "prompt": "a photo of a pill with a scratch",
        "focus_word": "scratch",
        "ref_prompt": "",
        "src_prompt": "",
    },
    {
        "normal": "data/003.png",               # 正常图路径
        "reference": "data/anomaly/003.png",    # 参考异常图路径
        "normal_mask": "./data/3.jpg",         # 正常图 mask 路径
        "reference_mask": "data/anomaly/003_mask.png",  # 参考图 mask 路径
        "prompt": "a photo of a hazelnut with a hole",
        "focus_word": "hole",
        "ref_prompt": "",
        "src_prompt": "",
    },
    {
        "normal": "data/anomaly/other/building/2.png",               # 正常图路径
        "reference": "data/anomaly/other/building/9717.jpg",    # 参考异常图路径
        "normal_mask": "data/anomaly/other/building/mask/2.png",          # 正常图 mask 路径
        "reference_mask": "data/anomaly/other/building/mask/9717.png",  # 参考图 mask 路径
        "prompt": "a photo of a building with a crack",
        "focus_word": "crack",
        "ref_prompt": "",
        "src_prompt": "",
    },
    {
        "normal": "data/anomaly/other/road/132.jpg",               # 正常图路径
        "reference": "data/anomaly/other/road/8.jpg",    # 参考异常图路径
        "normal_mask": "data/anomaly/other/road/mask/1.png",         # 正常图 mask 路径
        "reference_mask": "data/anomaly/other/road/mask/8.png",  # 参考图 mask 路径
        "prompt": "a photo of a railway with a rock on it",
        "focus_word": "rock",
        "ref_prompt": "",
        "src_prompt": "",
    },
    {
        "normal": "data/anomaly/other/solarpanel/1.jpg",               # 正常图路径
        "reference": "data/anomaly/other/solarpanel/2.jpg",    # 参考异常图路径
        "normal_mask": "data/anomaly/other/solarpanel/mask/1.png",         # 正常图 mask 路径
        "reference_mask": "data/anomaly/other/solarpanel/mask/2.png",  # 参考图 mask 路径
        "prompt": "a photo of a solarpanel with a guano",
        "focus_word": "guano",
        "ref_prompt": "",
        "src_prompt": "",
    },
    {
        "normal": "data/anomaly/other/wall/1.png",               # 正常图路径
        "reference": "data/anomaly/other/wall/4.png",    # 参考异常图路径
        "normal_mask": "data/anomaly/other/wall/mask/1.png",         # 正常图 mask 路径
        "reference_mask": "data/anomaly/other/wall/mask/4.png",  # 参考图 mask 路径
        "prompt": "a photo of a wall with a crack",
        "focus_word": "crack",
        "ref_prompt": "",
        "src_prompt": "",
    },
    {
        "normal": "data/anomaly/other/wall/3.png",               # 正常图路径
        "reference": "data/anomaly/other/wall/6.png",    # 参考异常图路径
        "normal_mask": "data/anomaly/other/wall/mask/3.png",         # 正常图 mask 路径
        "reference_mask": "data/anomaly/other/wall/mask/6.png",  # 参考图 mask 路径
        "prompt": "a photo of a wall with a crack",
        "focus_word": "crack",
        "ref_prompt": "",
        "src_prompt": "",
    },
]


def _to_model_dtype(x: torch.Tensor) -> torch.Tensor:
    return x.to(device=DEVICE, dtype=MODEL_DTYPE)


def get_model_size(img: Image.Image):
    """
    根据原图尺寸计算模型输入尺寸：
    1. 保持原图长宽比例
    2. 宽高均为 8 的倍数
    3. 像素总量不超过约 512×512
    4. 最长边不超过 1024
    """
    import math

    original_width, original_height = img.size

    if original_width <= 0 or original_height <= 0:
        raise ValueError("输入图片尺寸无效")

    max_pixels = 512 * 512
    max_side = 1024

    scale = min(
        1.0,
        math.sqrt(max_pixels / (original_width * original_height)),
        max_side / max(original_width, original_height)
    )

    target_width = max(8, int(round(original_width * scale / 8)) * 8)
    target_height = max(8, int(round(original_height * scale / 8)) * 8)

    # 防止四舍五入后超过像素预算
    while target_width * target_height > max_pixels:
        if target_width / original_width >= target_height / original_height:
            target_width -= 8
        else:
            target_height -= 8

    return target_width, target_height


def preprocess_image(img: Image.Image, size) -> torch.Tensor:
    img = img.convert("RGB")
    img = img.resize(size, Image.BICUBIC)

    tensor = T.ToTensor()(img)
    tensor = tensor.unsqueeze(0) * 2 - 1

    return _to_model_dtype(tensor)


def preprocess_mask(mask: Image.Image, size) -> torch.Tensor:
    # 使用 BOX 缩放，尽量保留缩小后的缺陷区域
    mask = mask.convert("L")
    mask = mask.resize(size, Image.BOX)
    tensor = T.ToTensor()(mask)
    tensor = (tensor > 0.0).float().squeeze(0)
    return _to_model_dtype(tensor)
def _build_equalizer(prompt: str, focus_word: Optional[str]) -> torch.Tensor:
    if focus_word:
        return get_equalizer(prompt, (focus_word,), (100,), tokenizer).to(device=DEVICE, dtype=MODEL_DTYPE)
    return torch.ones(1, 77, device=DEVICE, dtype=MODEL_DTYPE)


def load_example(idx: int):
    cfg = EXAMPLES[idx]
    return (
        _maybe_load_image(cfg["normal"], mode="RGB"),
        _maybe_load_image(cfg["reference"], mode="RGB"),
        _maybe_load_image(cfg["normal_mask"], mode="L"),
        _maybe_load_image(cfg["reference_mask"], mode="L"),
        cfg["prompt"],
        cfg["focus_word"],
        cfg["ref_prompt"],
        cfg["src_prompt"],
    )


def _sanitize_pair(start: float, end: float) -> Tuple[float, float]:
    start = max(0.0, min(1.0, start))
    end = max(0.0, min(1.0, end))
    if end < start:
        start, end = end, start
    return start, end



def optimize_reference_embedding(
    reference_image: Image.Image,
    target_prompt: str,
    reference_id: Optional[str] = None,
    defect_name: str = "scratch",
    num_steps: int = 500,
    learning_rate: float = 3e-3,
):
    """
    AGO：优化参考异常图对应的正向文本 Embedding。

    复用已经加载的 sd_model，不额外加载 Stable Diffusion。
    使用 FP32 Embedding 参数，送入 FP16 UNet 时再转换 dtype。
    """

    bank = MVTecBankSimple(
        bank_path="./VN_20261119_embed_bank"
    )

    category = "VN_20261119"
    defect = str(defect_name).strip().lower() or "unknown"

    # ---------- 1. 查询缓存 ----------
    if reference_id:
        if bank.exists(category, defect, str(reference_id)):
            cached = bank.load(
                category,
                defect,
                str(reference_id),
                map_location="cpu",
            )

            if (
                torch.is_tensor(cached)
                and cached.ndim == 3
                and cached.shape[0] == 1
                and torch.isfinite(cached).all()
            ):
                print(
                    f"[AGO Bank] HIT: {reference_id}",
                    flush=True,
                )
                return cached.to(
                    device=DEVICE,
                    dtype=MODEL_DTYPE,
                )

            print(
                f"[AGO Bank] 缓存无效，重新优化：{reference_id}",
                flush=True,
            )

    print("[AGO Bank] MISS，开始优化文本 Embedding", flush=True)

    # ---------- 2. 编码正向和负向文本 ----------
    tokenizer = sd_model.tokenizer
    text_encoder = sd_model.text_encoder
    unet = sd_model.unet
    vae = sd_model.vae

    pos_tokens = tokenizer(
        [target_prompt],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    )

    neg_tokens = tokenizer(
        [NEGATIVE_PROMPT],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    )

    with torch.no_grad():
        pos_init = text_encoder(
            pos_tokens.input_ids.to(DEVICE)
        )[0].detach().float()

        neg_embeddings = text_encoder(
            neg_tokens.input_ids.to(DEVICE)
        )[0].detach()

        # 参考图转成 [0, 1] 的 RGB Tensor
        ref_pil = reference_image.convert("RGB").resize(
            (512, 512),
            Image.Resampling.LANCZOS,
        )

        reference_tensor = T.ToTensor()(
            ref_pil
        ).unsqueeze(0).to(
            device=DEVICE,
            dtype=MODEL_DTYPE,
        )

    # FP32 可训练参数，避免直接用 FP16 参数优化
    pos_embedding = torch.nn.Parameter(pos_init.clone())

    optimizer = torch.optim.Adam(
        [pos_embedding],
        lr=learning_rate,
    )

    # ---------- 3. 冻结 UNet 参数 ----------
    original_requires_grad = [
        p.requires_grad for p in unet.parameters()
    ]

    for p in unet.parameters():
        p.requires_grad_(False)

    num_train_timesteps = int(
        sd_model.scheduler.config.num_train_timesteps
    )

    scaling_factor = vae.config.scaling_factor

    try:
        # 外层即使处于 no_grad，这里也重新开启梯度
        with torch.enable_grad():

            for step in range(num_steps):

                optimizer.zero_grad(set_to_none=True)

                # 与原始 AGO 一致：VAE 编码、随机采样
                with torch.no_grad():
                    image_512 = F.interpolate(
                        reference_tensor,
                        (512, 512),
                        mode="bilinear",
                        align_corners=False,
                    )

                    latents = vae.encode(
                        image_512 * 2.0 - 1.0
                    ).latent_dist.sample()

                    latents = latents * scaling_factor

                batch_size = latents.shape[0]

                # 随机扩散时间步
                t = torch.randint(
                    1,
                    num_train_timesteps,
                    (batch_size,),
                    dtype=torch.long,
                    device=DEVICE,
                )

                # 随机噪声
                noise = torch.randn_like(latents)

                latents_noisy = sd_model.scheduler.add_noise(
                    latents,
                    noise,
                    t,
                )

                latent_model_input = torch.cat(
                    [latents_noisy] * 2
                )

                tt = torch.cat([t] * 2)

                # 正向 Embedding 在这里转换为 UNet 的 dtype
                pos_for_unet = pos_embedding.to(
                    dtype=unet.dtype
                )

                neg_for_unet = neg_embeddings.to(
                    dtype=unet.dtype
                )

                embeddings = torch.cat(
                    [
                        pos_for_unet.expand(
                            batch_size, -1, -1
                        ),
                        neg_for_unet.expand(
                            batch_size, -1, -1
                        ),
                    ],
                    dim=0,
                )

                # UNet 预测噪声
                noise_pred = unet(
                    latent_model_input,
                    tt,
                    encoder_hidden_states=embeddings,
                ).sample

                noise_pred_cond, noise_pred_uncond = (
                    noise_pred.chunk(2)
                )

                # Classifier-Free Guidance
                noise_pred_guided = (
                    noise_pred_uncond
                    + GUIDANCE_SCALE
                    * (
                        noise_pred_cond
                        - noise_pred_uncond
                    )
                )

                # 原始 AGO 的噪声预测 MSE
                loss = F.mse_loss(
                    noise_pred_guided.float(),
                    noise.float(),
                    reduction="mean",
                )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"AGO loss 出现 NaN/Inf，step={step}"
                    )

                loss.backward()
                optimizer.step()

                if (step + 1) % 50 == 0 or step == 0:
                    print(
                        f"[AGO] step {step + 1}/{num_steps}, "
                        f"loss={loss.item():.6f}",
                        flush=True,
                    )

    finally:
        # 恢复 UNet 原来的梯度开关状态
        for p, old_state in zip(
            unet.parameters(),
            original_requires_grad,
        ):
            p.requires_grad_(old_state)

    # ---------- 4. 保存优化后的 Embedding ----------
    optimized_embedding = (
        pos_embedding.detach().float().cpu()
    )

    if reference_id:
        saved_path = bank.save(
            category,
            defect,
            str(reference_id),
            optimized_embedding,
        )
        print(
            f"[AGO Bank] 已保存：{saved_path}",
            flush=True,
        )

    return optimized_embedding.to(
        device=DEVICE,
        dtype=MODEL_DTYPE,
    )


def generate_anomaly(
    normal_image: Image.Image,
    reference_image: Image.Image,
    normal_mask: Image.Image,
    reference_mask: Image.Image,
    target_prompt: str,
    focus_word: str,
    self_start: float,
    self_end: float,
    cross_start: float,
    cross_end: float,
    start_layer: int,
    end_layer: int,
    ref_prompt: str,
    src_prompt: str,
    progress=gr.Progress(track_tqdm=True),
    model_size=None,
    reference_id: Optional[str] = None,
):
    if any(x is None for x in [normal_image, reference_image, normal_mask, reference_mask]):
        return None, "请同时上传正常图、参考异常图和两张mask。"
    self_start, self_end = _sanitize_pair(self_start, self_end)
    cross_start, cross_end = _sanitize_pair(cross_start, cross_end)
    start_layer = int(start_layer)
    end_layer = int(end_layer)
    if end_layer <= start_layer:
        return None, "END_LAYPER 需大于 START_LAYPER。"

    try:
        with torch.no_grad():
            # 保存正常图原始尺寸，最终输出时恢复
            original_size = normal_image.size

            # 默认保持原有尺寸策略；Patch 推理可显式指定 512×512
            if model_size is None:
                target_width, target_height = get_model_size(normal_image)
            else:
                target_width, target_height = map(int, model_size)
                if target_width <= 0 or target_height <= 0:
                    raise ValueError(f"模型输入尺寸无效：{model_size}")
                if target_width % 8 != 0 or target_height % 8 != 0:
                    raise ValueError(
                        f"模型输入宽高必须是 8 的倍数：{model_size}"
                    )

            print(
                f"原图尺寸: {original_size}, "
                f"模型输入尺寸: {(target_width, target_height)}",
                flush=True
            )

            # 正常图、参考图、两张 mask 使用完全相同的尺寸
            src_img = preprocess_image(
                normal_image, (target_width, target_height)
            )
            ref_img = preprocess_image(
                reference_image, (target_width, target_height)
            )
            src_mask = preprocess_mask(
                normal_mask, (target_width, target_height)
            )
            ref_mask = preprocess_mask(
                reference_mask, (target_width, target_height)
            )

            # ===== 临时诊断：检查输入 mask 数值 =====
            for name, mask in [
                ("src_mask（正常图）", src_mask),
                ("ref_mask（参考异常图）", ref_mask),
            ]:
                mask_check = mask.detach().float()

                print(f"\\n[{name}]")
                print("shape:", tuple(mask_check.shape), flush=True)
                print("dtype:", mask_check.dtype, flush=True)
                print("min:", mask_check.min().item(), flush=True)
                print("max:", mask_check.max().item(), flush=True)
                print("mean:", mask_check.mean().item(), flush=True)
                print("零值比例:", (mask_check == 0).float().mean().item(), flush=True)
                print("1值比例:", (mask_check == 1).float().mean().item(), flush=True)
                print("非有限值数量:", (~torch.isfinite(mask_check)).sum().item(), flush=True)
                print("唯一值（最多20个）:", torch.unique(mask_check)[:20].tolist(), flush=True)

            lbl = LocalBlend(src_mask.float())
            prompts = [target_prompt, target_prompt, target_prompt]

            # AGO：优化参考异常图的正向文本 Embedding
            opt_embeddings = optimize_reference_embedding(
                reference_image=reference_image,
                target_prompt=target_prompt,
                reference_id=reference_id,
                defect_name=focus_word,
                num_steps=500,
                learning_rate=3e-3,
            )


            ref_latent, ref_latents_list = sd_model.invert(
                ref_img,
                ref_prompt,
                guidance_scale=GUIDANCE_SCALE,
                num_inference_steps=NUM_INFERENCE_STEPS,
                return_intermediates=True,
            )
            src_latent, src_latents_list = sd_model.invert(
                src_img,
                src_prompt,
                guidance_scale=GUIDANCE_SCALE,
                num_inference_steps=NUM_INFERENCE_STEPS,
                return_intermediates=True,
            )
            ref_latent = ref_latent.expand(len(prompts), -1, -1, -1)
            src_latent = src_latent.expand(len(prompts), -1, -1, -1)

            equalizer = _build_equalizer(target_prompt, focus_word.strip())
            editor = McaControlReplace(
                prompts,
                tokenizer,
                [0, 1, 2, 3],
                (self_start, self_end),
                (cross_start, cross_end),
                equalizer,
                START_STEP,
                END_STEP,
                start_layer,
                end_layer,
                mask_s=ref_mask.float(),
                mask_t=src_mask.float(),
                total_steps=NUM_INFERENCE_STEPS,
            )
            regiter_attention_editor_diffusers(sd_model, editor)

            image = sd_model(
                prompts,
                height=target_height,
                width=target_width,
                latents=src_latent,
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                ref_intermediate_latents=[ref_latents_list, src_latents_list],
                lbl=lbl,
                neg_prompt=NEGATIVE_PROMPT,
                opt_embeddings=opt_embeddings,
                mask_r=ref_mask.float(),
                mask_t=src_mask.float(),
            )

            if isinstance(image, tuple):
                image = image[0]
            # ===== 检查模型原始输出是否存在 NaN / Inf =====
            result = image[-1].detach().float().cpu()

            nan_count = torch.isnan(result).sum().item()
            inf_count = torch.isinf(result).sum().item()
            finite_mask = torch.isfinite(result)

            print("\n========== 模型输出数值检查 ==========", flush=True)
            print("Tensor shape:", tuple(result.shape), flush=True)
            print("Tensor dtype:", result.dtype, flush=True)
            print("NaN 数量:", nan_count, flush=True)
            print("Inf 数量:", inf_count, flush=True)

            if finite_mask.any():
                finite_values = result[finite_mask]
                print("有效数值最小值:", finite_values.min().item(), flush=True)
                print("有效数值最大值:", finite_values.max().item(), flush=True)
            else:
                print("警告：模型输出全部是 NaN 或 Inf！", flush=True)

            print("是否全部为零:", bool(torch.all(result == 0).item()), flush=True)
            print("======================================\n", flush=True)

            # 保持原有生成流程，不进行 NaN/Inf 修复
            result = result.clamp(0, 1)
            result_image = T.ToPILImage()(result)

            # 恢复正常图原始尺寸
            if result_image.size != original_size:
                result_image = result_image.resize(
                    original_size, Image.LANCZOS
                )

            print(
                f"生成尺寸: {image.shape[-1]}x{image.shape[-2]}, "
                f"最终输出尺寸: {result_image.size}",
                flush=True
            )

            return result_image, "生成完成"
    except Exception as exc:
        import traceback
        print("\\n========== O2MAG 完整 Python 错误堆栈 ==========", flush=True)
        traceback.print_exc()
        print("========== 错误堆栈结束 ==========" , flush=True)
        return None, f"生成失败: {exc}"


with gr.Blocks() as demo:
    gr.Markdown(
        "# Mask-guided anomaly generation\n"
        "上传正常图、参考异常图以及对应两张mask，调节四个关键参数后生成带异常的目标图像。"
    )
    with gr.Row():
        with gr.Column():
            normal_image = gr.Image(label="正常图 (target)", type="pil", height=320)
            reference_image = gr.Image(label="参考异常图 (source)", type="pil", height=320)
        with gr.Column():
            normal_mask = gr.Image(
                label="正常图 mask (白色为生成区域)", type="pil", image_mode="L", height=320
            )
            reference_mask = gr.Image(
                label="参考异常图 mask (白色为异常区域)", type="pil", image_mode="L", height=320
            )

    with gr.Row():
        target_prompt = gr.Textbox(
            label="目标提示词 (Target Prompt)",
            value="a photo of a hazelnut with a crack",
        )
        focus_word = gr.Textbox(
            label="需要放大的token (可选，例: crack)", value="crack", placeholder="留空则不放大"
        )
    with gr.Row():
        ref_prompt = gr.Textbox(label="参考图提示词 (Reference Prompt)", value="")
        src_prompt = gr.Textbox(label="正常图提示词 (Source Prompt)", value="")

    with gr.Accordion("示例预设 (点击按钮自动填充图片和提示词)", open=False):
        gr.Markdown("请在代码中的 EXAMPLES 列表填写四组路径/提示词。点击下方按钮自动加载对应输入。")
        btns = []
        for i in range(9):
            if i==0:
                btns.append(gr.Button(f"示例 {i+1}: hazelnut with a crack", variant="secondary"))
            if i==1:
                btns.append(gr.Button(f"示例 {i+1}: bottle with a contamination", variant="secondary"))
            if i==2:
                btns.append(gr.Button(f"示例 {i+1}: pill with a scratch", variant="secondary"))
            if i==3:
                btns.append(gr.Button(f"示例 {i+1}: hazelnut with a hole in zero-shot setting", variant="secondary"))
            if i==4:
                btns.append(gr.Button(f"示例 {i+1}: building anomaly", variant="secondary"))
            if i==5:
                btns.append(gr.Button(f"示例 {i+1}: railway anomaly", variant="secondary"))
            if i==6:
                btns.append(gr.Button(f"示例 {i+1}: solarpanel anomaly", variant="secondary"))
            if i==7:
                btns.append(gr.Button(f"示例 {i+1}: wall anomaly", variant="secondary"))
            if i==8:
                btns.append(gr.Button(f"示例 {i+1}: wall with a crack in zero-shot setting", variant="secondary"))
        for i, btn in enumerate(btns):
            btn.click(
                fn=lambda idx=i: load_example(idx),
                inputs=None,
                outputs=[
                    normal_image,
                    reference_image,
                    normal_mask,
                    reference_mask,
                    target_prompt,
                    focus_word,
                    ref_prompt,
                    src_prompt,
                ],
                queue=False,
            )

    with gr.Row():
        self_start = gr.Slider(0, 1, value=0.0, step=0.01, label="self_replace_steps 起始")
        self_end = gr.Slider(0, 1, value=0.10, step=0.01, label="self_replace_steps 结束")
    with gr.Row():
        cross_start = gr.Slider(0, 1, value=0.40, step=0.01, label="cross_replace_steps 起始")
        cross_end = gr.Slider(0, 1, value=0.80, step=0.01, label="cross_replace_steps 结束")
    with gr.Row():
        start_layer = gr.Slider(0, 16, value=9, step=1, label="START_LAYPER (含)")
        end_layer = gr.Slider(1, 16, value=16, step=1, label="END_LAYPER (不含)")

    generate_btn = gr.Button("生成图像", variant="primary")
    output_image = gr.Image(label="生成结果", type="pil", height=320)
    status = gr.Textbox(label="状态", interactive=False)
    gr.ClearButton(
        [normal_image, reference_image, normal_mask, reference_mask, output_image, status],
        value="清空所有输入",
    )

    generate_btn.click(
        fn=generate_anomaly,
        inputs=[
            normal_image,
            reference_image,
            normal_mask,
            reference_mask,
            target_prompt,
            focus_word,
            self_start,
            self_end,
            cross_start,
            cross_end,
            start_layer,
            end_layer,
            ref_prompt,
            src_prompt,
        ],
        outputs=[output_image, status],
    )


if __name__ == "__main__":
    demo.queue(api_open=False).launch()
