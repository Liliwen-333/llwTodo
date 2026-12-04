from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import numpy as np
import csv
import re
import traceback

from app_edit_anomaly_mask import generate_anomaly


# =========================
# 1. 数据路径
# =========================
ROOT = Path("VN_20261119")

OK_DIR = ROOT / "ok"
NG_DIR = ROOT / "ng"
OKMASK_DIR = ROOT / "okmask"
NGMASK_DIR = ROOT / "ngmask"

OUT_DIR = ROOT / "VN_patch_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PATCH_H = 232
PATCH_W = 232

# 五个 232×232 Patch，纵向重叠 49 像素
PATCH_STARTS = [0, 183, 366, 549, 732]

# =========================
# 2. 模型生成参数
# =========================
TARGET_PROMPT = (
    "a photo of an industrial metal surface with a realistic scratch defect"
)
FOCUS_WORD = "scratch"

SELF_START = 0.0
SELF_END = 0.10
CROSS_START = 0.40
CROSS_END = 0.80

START_LAYER = 9
END_LAYER = 16

# =========================
# 3. 工具函数
# =========================
def get_images(folder, extensions=(".bmp", ".png", ".jpg", ".jpeg")):
    return sorted([
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    ])


def to_rgb_image(obj):
    if isinstance(obj, Image.Image):
        return obj.convert("RGB")

    if isinstance(obj, np.ndarray):
        arr = np.asarray(obj)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")

    if isinstance(obj, (str, Path)):
        return Image.open(obj).convert("RGB")

    raise TypeError(f"无法识别生成结果类型：{type(obj)}")


def make_reference_patch(ref_img, ref_mask):
    """
    根据 NG Mask 的 bbox 裁剪参考缺陷，
    NG 图与 NG Mask 同步裁剪，再等比例缩放到 Patch 尺寸。
    """
    mask = ref_mask.convert("L")
    arr = np.array(mask)
    ys, xs = np.where(arr > 0)

    if len(xs) == 0:
        raise ValueError("NG Mask 中没有白色缺陷区域")

    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1

    pad_x = max(8, int((x2 - x1) * 0.12))
    pad_y = max(8, int((y2 - y1) * 0.12))

    x1 = max(0, x1 - pad_x)
    x2 = min(ref_img.width, x2 + pad_x)
    y1 = max(0, y1 - pad_y)
    y2 = min(ref_img.height, y2 + pad_y)

    crop_img = ref_img.crop((x1, y1, x2, y2))
    crop_mask = mask.crop((x1, y1, x2, y2))

    # 等比例缩放，避免参考缺陷形状被拉伸
    size = (PATCH_W, PATCH_H)
    fitted_img = ImageOps.contain(
        crop_img, size, method=Image.Resampling.LANCZOS
    )
    fitted_mask = crop_mask.resize(
        fitted_img.size, Image.Resampling.NEAREST
    )

    canvas_img = Image.new("RGB", size, (127, 127, 127))
    canvas_mask = Image.new("L", size, 0)

    ox = (PATCH_W - fitted_img.width) // 2
    oy = (PATCH_H - fitted_img.height) // 2

    canvas_img.paste(fitted_img, (ox, oy))
    canvas_mask.paste(fitted_mask, (ox, oy))

    return canvas_img, canvas_mask


def patch_weight(index, count):
    """
    对 Patch 重叠区域进行线性加权。
    """
    w = np.ones(PATCH_H, dtype=np.float32)
    overlap = 49

    if index > 0:
        w[:overlap] = np.linspace(0.05, 1.0, overlap)

    if index < count - 1:
        w[-overlap:] = np.linspace(1.0, 0.05, overlap)

    return w[:, None]


def safe_name(name):
    return re.sub(r'[\\/:*?"<>| ]+', "_", name)



def save_comparison(original, mask, ref_img, ref_mask,
                    generated, save_path):
    """
    保存五图横向对比：
    OK Mask、OK 原图、NG 原图、NG Mask、最终生成图。
    """
    original = original.convert("RGB")
    generated = generated.convert("RGB")
    mask = mask.convert("L")
    ref_img = ref_img.convert("RGB")
    ref_mask = ref_mask.convert("L")

    display_size = original.size

    # 统一显示尺寸
    if generated.size != display_size:
        generated = generated.resize(
            display_size, Image.Resampling.LANCZOS
        )

    if ref_img.size != display_size:
        ref_img = ref_img.resize(
            display_size, Image.Resampling.LANCZOS
        )

    if mask.size != display_size:
        mask = mask.resize(
            display_size, Image.Resampling.NEAREST
        )

    if ref_mask.size != display_size:
        ref_mask = ref_mask.resize(
            display_size, Image.Resampling.NEAREST
        )

    # OK Mask：黑底白色目标区域
    ok_mask_display = Image.new(
        "RGB", display_size, (0, 0, 0)
    )
    ok_mask_display.paste(
        Image.new("RGB", display_size, (255, 255, 255)),
        mask=mask
    )

    # NG Mask：黑底白色参考异常区域
    ng_mask_display = Image.new(
        "RGB", display_size, (0, 0, 0)
    )
    ng_mask_display.paste(
        Image.new("RGB", display_size, (255, 255, 255)),
        mask=ref_mask
    )

    items = [
        ("OK Mask", ok_mask_display),
        ("OK 原图", original),
        ("NG 原图", ref_img),
        ("NG Mask", ng_mask_display),
        ("最终生成图", generated),
    ]

    gap = 12
    label_h = 32
    W, H = display_size

    canvas_width = len(items) * W + (len(items) + 1) * gap
    canvas_height = H + label_h + 2 * gap

    canvas = Image.new(
        "RGB", (canvas_width, canvas_height), (245, 245, 245)
    )
    draw = ImageDraw.Draw(canvas)

    x = gap
    for label, img in items:
        draw.text((x, gap), label, fill=(0, 0, 0))
        canvas.paste(img, (x, label_h + gap))
        x += W + gap

    canvas.save(save_path)


# =========================
# 4. 单张 OK 图 + 单张 Mask
# =========================
def generate_one(normal, target_mask, ref_img, ref_mask, mask_path, index):
    W, H = normal.size

    if (W, H) != (232, 964):
        raise ValueError(f"OK 图尺寸不是 232x964：{W}x{H}")

    target_mask = target_mask.convert("L")
    target_mask = target_mask.point(lambda x: 255 if x > 0 else 0)

    original_np = np.array(normal).astype(np.float32)
    accum = np.zeros_like(original_np, dtype=np.float32)
    weight_sum = np.zeros((H, W), dtype=np.float32)

    ref_patch, ref_mask_patch = make_reference_patch(ref_img, ref_mask)

    generated_patch_count = 0

    for patch_index, y0 in enumerate(PATCH_STARTS):
        y1 = y0 + PATCH_H

        normal_patch = normal.crop((0, y0, W, y1))
        mask_patch = target_mask.crop((0, y0, W, y1))

        mask_arr = np.array(mask_patch)
        if np.count_nonzero(mask_arr) == 0:
            print(f"  Patch {patch_index + 1}: 没有目标区域，跳过")
            continue

        print(
            f"  Patch {patch_index + 1}/{len(PATCH_STARTS)} "
            f"y={y0}:{y1}，Mask像素={np.count_nonzero(mask_arr)}"
        )

        result, message = generate_anomaly(
            normal_image=normal_patch,
            reference_image=ref_patch,
            normal_mask=mask_patch,
            reference_mask=ref_mask_patch,
            target_prompt=TARGET_PROMPT,
            focus_word=FOCUS_WORD,
            self_start=SELF_START,
            self_end=SELF_END,
            cross_start=CROSS_START,
            cross_end=CROSS_END,
            start_layer=START_LAYER,
            end_layer=END_LAYER,
            ref_prompt="",
            src_prompt="",
            model_size=(512, 512),
        )

        if result is None:
            print(f"  Patch生成失败：{message}")
            continue

        result = to_rgb_image(result).resize(
            (W, PATCH_H), Image.Resampling.LANCZOS
        )

        generated_np = np.array(result).astype(np.float32)

        # 仅在目标 Mask 内融合生成结果
        mask_float = (mask_arr > 0).astype(np.float32)
        y_weight = patch_weight(patch_index, len(PATCH_STARTS))
        weight = y_weight * mask_float

        accum[y0:y1] += generated_np * weight[:, :, None]
        weight_sum[y0:y1] += weight

        generated_patch_count += 1

    # 没有生成成功的区域保留原图
    output_np = original_np.copy()
    valid = weight_sum > 0

    output_np[valid] = (
        accum[valid] / weight_sum[valid, None]
    )

    output_np = np.clip(output_np, 0, 255).astype(np.uint8)
    output = Image.fromarray(output_np)

    # 最后再次硬约束：Mask 外严格保持原图像素
    mask_np = np.array(target_mask) > 0
    final_np = np.array(normal).copy()
    final_np[mask_np] = output_np[mask_np]
    final_image = Image.fromarray(final_np)

    return final_image, generated_patch_count


# =========================
# 5. 主程序
# =========================
def main():
    ok_images = get_images(OK_DIR, (".bmp", ".png", ".jpg", ".jpeg"))
    ng_images = get_images(NG_DIR, (".bmp", ".png", ".jpg", ".jpeg"))
    ok_masks = get_images(OKMASK_DIR, (".png", ".bmp"))
    ng_masks = get_images(NGMASK_DIR, (".png", ".bmp"))

    if not ok_images:
        raise FileNotFoundError(f"没有找到 OK 原图：{OK_DIR}")

    if not ng_images:
        raise FileNotFoundError(f"没有找到 NG 原图：{NG_DIR}")

    if not ok_masks:
        raise FileNotFoundError(f"没有找到 OK Mask：{OKMASK_DIR}")

    if not ng_masks:
        raise FileNotFoundError(f"没有找到 NG Mask：{NGMASK_DIR}")

    # 固定一张 OK 原图和一组 NG 参考数据
    ok_path = OK_DIR / "Roi_0_236553_4_OK(Mask_0).bmp"
    ng_path = NG_DIR / "ROI000-3_4_NG(Mask_0).bmp"
    ng_mask_path = NGMASK_DIR / "ng_mask.png"

    for path in [ok_path, ng_path, ng_mask_path]:
        if not path.is_file():
            raise FileNotFoundError(f"测试文件不存在：{path}")

    normal = Image.open(ok_path).convert("RGB")
    ref_img = Image.open(ng_path).convert("RGB")
    ref_mask = Image.open(ng_mask_path).convert("L")

    print("=" * 60)
    print(f"OK 原图：{ok_path}")
    print(f"NG 原图：{ng_path}")
    print(f"NG Mask：{ng_mask_path}")
    print(f"OK Mask 数量：{len(ok_masks)}")
    print("=" * 60)

    if normal.size != (232, 964):
        raise ValueError(f"OK 原图尺寸错误：{normal.size}")

    if ref_img.size != ref_mask.size:
        raise ValueError(
            f"NG 图和 NG Mask 尺寸不一致：{ref_img.size} / {ref_mask.size}"
        )

    log_path = OUT_DIR / "generation_log.csv"

    with open(log_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "序号", "OK原图", "OK Mask", "生成结果",
            "成功生成Patch数", "状态", "错误信息"
        ])

        for i, mask_path in enumerate(ok_masks, 1):
            name = safe_name(mask_path.stem)
            output_path = OUT_DIR / f"{i:02d}_{name}_generated.png"
            compare_path = OUT_DIR / f"{i:02d}_{name}_comparison.png"

            print(f"\n[{i}/{len(ok_masks)}] 开始生成：{mask_path.name}")

            try:
                target_mask = Image.open(mask_path).convert("L")

                if target_mask.size != normal.size:
                    raise ValueError(
                        f"Mask尺寸与OK图不一致：{target_mask.size}"
                    )

                result, patch_count = generate_one(
                    normal, target_mask,
                    ref_img, ref_mask,
                    mask_path, i
                )

                result.save(output_path)
                save_comparison(
                    normal,
                    target_mask,
                    ref_img,
                    ref_mask,
                    result,
                    compare_path
                )

                status = "success" if patch_count > 0 else "no_valid_patch"

                writer.writerow([
                    i, ok_path.name, mask_path.name,
                    output_path.name, patch_count, status, ""
                ])
                f.flush()

                print(f"生成完成：{output_path}")
                print(f"对比图：{compare_path}")

            except Exception as e:
                error = str(e)
                writer.writerow([
                    i, ok_path.name, mask_path.name,
                    output_path.name, 0, "failed", error
                ])
                f.flush()

                print(f"生成失败：{error}")
                traceback.print_exc()

    print("\n" + "=" * 60)
    print("全部任务结束")
    print(f"结果目录：{OUT_DIR.resolve()}")
    print(f"生成日志：{log_path.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
