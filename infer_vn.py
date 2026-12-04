#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import csv
import random
import time
import traceback
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image


ROOT = Path("VN_20261119")
OUTPUT_DIR = Path("VN_20261119_output")

OK_DIR = ROOT / "ok"
OK_MASK_DIR = ROOT / "okmask"
REFERENCE_DIR = ROOT / "reference_anomaly"
REFERENCE_MASK_DIR = ROOT / "reference_mask"
REPORT_PATH = ROOT / "reference_selection_report.json"


def load_rgb(path):
    return Image.open(path).convert("RGB")


def load_mask(path, target_size=None):
    mask = Image.open(path).convert("L")

    if target_size is not None and mask.size != target_size:
        mask = mask.resize(target_size, Image.Resampling.NEAREST)

    # 转换为严格的黑白二值 Mask
    arr = np.array(mask)
    arr = np.where(arr > 0, 255, 0).astype(np.uint8)

    return Image.fromarray(arr, mode="L")


def calculate_generated_mask(normal_image, result_image,
                             normal_mask, threshold=15):
    """
    根据生成图与原始 OK 图的像素差异计算近似异常 Mask，
    并限制在 OK Mask 指定的区域内。
    """

    normal = np.asarray(normal_image.convert("RGB"), dtype=np.int16)
    result = np.asarray(result_image.convert("RGB"), dtype=np.int16)
    allowed = np.asarray(normal_mask.convert("L")) > 0

    if normal.shape != result.shape:
        result_image = result_image.resize(
            normal_image.size, Image.Resampling.LANCZOS
        )
        result = np.asarray(result_image.convert("RGB"), dtype=np.int16)

    # RGB 三通道平均绝对差异
    diff = np.abs(normal - result).mean(axis=2)

    # 只保留 OK Mask 区域内超过阈值的变化
    generated_mask = (diff > threshold) & allowed

    mask_array = np.where(
        generated_mask, 255, 0
    ).astype(np.uint8)

    return Image.fromarray(mask_array, mode="L")


def show_comparison(normal, reference, reference_mask,
                    normal_mask, result, generated_mask,
                    save_path, title="O2MAG Result"):
    """
    两行三列展示：
    第一行：OK 原图、参考异常图、参考 Mask
    第二行：OK Mask、生成异常图、生成异常 Mask
    """

    images = [
        normal,
        reference,
        reference_mask,
        normal_mask,
        result,
        generated_mask,
    ]

    titles = [
        "Original OK Image",
        "Reference Anomaly",
        "Reference Mask",
        "Target OK Mask",
        "Generated Anomaly",
        "Generated Anomaly Mask",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    for ax, img, name in zip(axes.flat, images, titles):
        ax.imshow(img, cmap="gray" if img.mode == "L" else None)
        ax.set_title(name, fontsize=12)
        ax.axis("off")

    fig.suptitle(title, fontsize=15)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def get_report_pairs(report_path):
    """
    严格读取筛选报告中的 matched_pairs。
    不扫描目录，不重新组合 OK Mask 和 Reference。
    """
    report_path = Path(report_path)

    if not report_path.is_file():
        raise FileNotFoundError(f"筛选报告不存在：{report_path}")

    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    normal_path = Path(report["normal_image"])
    if not normal_path.is_file():
        raise FileNotFoundError(f"报告中的 OK 原图不存在：{normal_path}")

    raw_pairs = report.get("matched_pairs")
    if not isinstance(raw_pairs, list) or not raw_pairs:
        raise RuntimeError("筛选报告中没有有效的 matched_pairs")

    pairs = []
    required_keys = ("ok_mask", "reference_image", "reference_mask")

    for item in raw_pairs:
        pair_id = item.get("pair_id", len(pairs) + 1)

        missing_keys = [key for key in required_keys if not item.get(key)]
        if missing_keys:
            raise RuntimeError(
                f"Pair {pair_id} 缺少字段：{missing_keys}"
            )

        ok_mask_path = Path(item["ok_mask"])
        reference_path = Path(item["reference_image"])
        reference_mask_path = Path(item["reference_mask"])

        for name, file_path in [
            ("OK Mask", ok_mask_path),
            ("Reference", reference_path),
            ("Reference Mask", reference_mask_path),
        ]:
            if not file_path.is_file():
                raise FileNotFoundError(
                    f"Pair {pair_id} 的{name}不存在：{file_path}"
                )

        pairs.append((
            pair_id,
            ok_mask_path,
            reference_path,
            reference_mask_path,
        ))

    return normal_path, pairs


def main():
    parser = argparse.ArgumentParser(
        description="VN_20261119 O2MAG 异常生成与六图对比"
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="真正执行模型推理"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="最多执行多少组，0 表示全部"
    )

    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="从第几组任务开始，使用从 0 开始的索引"
    )

    parser.add_argument(
        "--diff-threshold",
        type=float,
        default=15,
        help="生成 Mask 的 RGB 平均绝对差异阈值，默认 15"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机选择 OK 原图的随机种子"
    )

    args = parser.parse_args()

    # 从筛选报告读取固定 OK 原图和严格匹配的配对
    normal_path, report_pairs = get_report_pairs(REPORT_PATH)
    normal_image = load_rgb(normal_path)

    # 每组 matched_pair 独立构建一个任务，不做笛卡尔积
    tasks = []

    for pair_id, ok_mask_path, ref_path, ref_mask_path in report_pairs:
        normal_mask = load_mask(ok_mask_path, normal_image.size)

        if np.asarray(normal_mask).max() == 0:
            raise RuntimeError(
                f"Pair {pair_id} 的 OK Mask 为空：{ok_mask_path}"
            )

        tasks.append((
            ok_mask_path,
            normal_mask,
            ref_path,
            ref_mask_path,
        ))

    if not tasks:
        raise RuntimeError("筛选报告没有可执行的合法配对任务")

    start_index = max(0, args.start_index)

    if start_index >= len(tasks):
        raise ValueError(
            f"起始任务索引超出范围：{start_index}，任务总数：{len(tasks)}"
        )

    if args.limit > 0:
        tasks = tasks[start_index:start_index + args.limit]
    else:
        tasks = tasks[start_index:]

    print("=" * 65)
    print(f"OK 原图：{normal_path}")
    print(f"OK 原图尺寸：{normal_image.size}")
    print(f"筛选报告配对数量：{len(report_pairs)}")
    print(f"有效合法配对任务数：{len(tasks)}")
    print(f"生成 Mask 差异阈值：{args.diff_threshold}")
    print(f"输出目录：{OUTPUT_DIR.resolve()}")
    print("=" * 65)

    if not args.execute:
        print("\n当前为检查模式，没有加载模型，也没有执行生成。")
        print("确认后使用 --execute --limit 1 先测试一组。")
        return

    # 创建输出目录
    generated_dir = OUTPUT_DIR / "generated"
    generated_mask_dir = OUTPUT_DIR / "generated_mask"
    preview_dir = OUTPUT_DIR / "preview"

    generated_dir.mkdir(parents=True, exist_ok=True)
    generated_mask_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    # 延迟加载模型，检查模式不加载
    from app_edit_anomaly_mask import generate_anomaly

    log_path = OUTPUT_DIR / "inference_log.csv"

    fieldnames = [
        "ok_image",
        "ok_mask",
        "reference_image",
        "reference_mask",
        "generated_image",
        "generated_mask",
        "preview",
        "status",
        "message",
        "elapsed_seconds",
    ]

    with open(log_path, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for index, task in enumerate(tasks, start=1):
            ok_mask_path, normal_mask, ref_path, ref_mask_path = task

            ref_name = ref_path.stem
            ok_mask_name = ok_mask_path.stem

            output_name = f"{ok_mask_name}_{ref_name}"

            output_image_path = generated_dir / f"{output_name}.png"
            output_mask_path = generated_mask_dir / f"{output_name}_mask.png"
            preview_path = preview_dir / f"{output_name}_comparison.png"

            print("\n" + "=" * 65)
            print(f"[{index}/{len(tasks)}] 开始生成：{output_name}")

            start_time = time.time()
            status = "failed"
            message = ""

            try:
                reference_image = load_rgb(ref_path)

                # 参考 Mask 与参考图保持相同尺寸
                reference_mask = load_mask(
                    ref_mask_path,
                    reference_image.size
                )

                if np.asarray(reference_mask).max() == 0:
                    raise RuntimeError(
                        f"参考 Mask 为空：{ref_mask_path}"
                    )

                # 调用 O2MAG 原始生成函数，保留原有参数
                result, message = generate_anomaly(
                    normal_image=normal_image,
                    reference_image=reference_image,
                    normal_mask=normal_mask,
                    reference_mask=reference_mask,
                    target_prompt=(
                        "a photo of an industrial metal surface "
                        "with a local surface variation"
                    ),
                    focus_word="surface",
                    self_start=0.0,
                    self_end=0.5,
                    cross_start=0.2,
                    cross_end=0.9,
                    start_layer=9,
                    end_layer=16,
                    ref_prompt="",
                    src_prompt="",
                    reference_id=str(ref_path),
                )

                if result is None:
                    raise RuntimeError(str(message))

                if not isinstance(result, Image.Image):
                    raise TypeError(
                        f"生成结果不是 PIL Image：{type(result)}"
                    )

                # 统一到 OK 原图尺寸
                if result.size != normal_image.size:
                    result = result.resize(
                        normal_image.size,
                        Image.Resampling.LANCZOS
                    )

                # 计算生成异常 Mask
                generated_mask = calculate_generated_mask(
                    normal_image=normal_image,
                    result_image=result,
                    normal_mask=normal_mask,
                    threshold=args.diff_threshold,
                )

                # 保存生成图和生成 Mask
                result.save(output_image_path)
                generated_mask.save(output_mask_path)

                # 保存六图对比图
                show_comparison(
                    normal=normal_image,
                    reference=reference_image,
                    reference_mask=reference_mask,
                    normal_mask=normal_mask,
                    result=result,
                    generated_mask=generated_mask,
                    save_path=preview_path,
                    title=output_name,
                )

                status = "success"
                print(f"[成功] 生成图：{output_image_path}")
                print(f"[成功] 生成 Mask：{output_mask_path}")
                print(f"[成功] 六图对比：{preview_path}")

            except Exception as exc:
                message = str(exc)
                print(f"[失败] {message}")
                traceback.print_exc()

            elapsed = time.time() - start_time

            writer.writerow({
                "ok_image": str(normal_path),
                "ok_mask": str(ok_mask_path),
                "reference_image": str(ref_path),
                "reference_mask": str(ref_mask_path),
                "generated_image": str(output_image_path)
                    if status == "success" else "",
                "generated_mask": str(output_mask_path)
                    if status == "success" else "",
                "preview": str(preview_path)
                    if status == "success" else "",
                "status": status,
                "message": message,
                "elapsed_seconds": round(elapsed, 2),
            })

            csv_file.flush()

            print(f"状态：{status}，耗时：{elapsed:.2f} 秒")

    print("\n" + "=" * 65)
    print("全部任务执行结束。")
    print(f"生成图目录：{generated_dir.resolve()}")
    print(f"生成 Mask 目录：{generated_mask_dir.resolve()}")
    print(f"六图对比目录：{preview_dir.resolve()}")
    print(f"推理日志：{log_path.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    main()
