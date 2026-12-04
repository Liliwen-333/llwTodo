#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
O2MAG 数据集批量异常生成脚本

默认目录约定：
dataset/
  ok/                                  正常图
  ng/crack/                            划痕参考图
  ng/blackpoint/                       黑点参考图
  ng/whitepoint/                       白点参考图

mask_results/
  okmask/<正常图文件名不含扩展名>.png
  ngmask/<类别>/<参考图文件名不含扩展名>.png

运行前请先检查 mask_results/preview 中的候选 mask。
本脚本复用 app_edit_anomaly_mask.py 中的原始 generate_anomaly()，
不会启动 Gradio 页面；导入 app 模块时会加载一次 SD 模型。
"""

import argparse
import csv
import gc
import itertools
import sys
import time
import traceback
from pathlib import Path

from PIL import Image, UnidentifiedImageError

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

CATEGORY_CONFIG = {
    "crack": {
        "prompt": "a photo of an industrial metal surface with a scratch",
        "focus_word": "scratch",
    },
    "blackpoint": {
        "prompt": "a photo of an industrial metal surface with a black spot",
        "focus_word": "black spot",
    },
    "whitepoint": {
        "prompt": "a photo of an industrial metal surface with a white spot",
        "focus_word": "white spot",
    },
}

CSV_FIELDS = [
    "normal_image",
    "reference_image",
    "category",
    "output_image",
    "status",
    "message",
    "elapsed_seconds",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="使用 O2MAG 对正常图和异常参考图进行批量异常生成"
    )
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--mask-root", type=Path, default=Path("mask_results"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=list(CATEGORY_CONFIG),
        default=list(CATEGORY_CONFIG),
        help="要运行的缺陷类别",
    )
    parser.add_argument(
        "--limit-per-category",
        type=int,
        default=0,
        help="每类最多处理多少个正常图-参考图组合；0 表示不限制",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="整个任务最多处理多少个组合；0 表示不限制",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查图片和 mask 配对并打印任务，不加载模型",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="不跳过已有输出；默认自动跳过已经存在的结果",
    )
    parser.add_argument(
        "--self-start", type=float, default=0.0,
        help="self_replace_steps 起始值，默认 0.0",
    )
    parser.add_argument(
        "--self-end", type=float, default=0.10,
        help="self_replace_steps 结束值，默认 0.10",
    )
    parser.add_argument(
        "--cross-start", type=float, default=0.40,
        help="cross_replace_steps 起始值，默认 0.40",
    )
    parser.add_argument(
        "--cross-end", type=float, default=0.80,
        help="cross_replace_steps 结束值，默认 0.80",
    )
    parser.add_argument("--start-layer", type=int, default=9)
    parser.add_argument("--end-layer", type=int, default=16)
    parser.add_argument("--ref-prompt", default="")
    parser.add_argument("--src-prompt", default="")
    return parser.parse_args()


def list_images(folder: Path):
    if not folder.is_dir():
        return []
    files = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(files, key=lambda p: p.name.lower())


def find_mask(mask_folder: Path, image_path: Path):
    """按文件 stem 匹配 mask，优先 PNG。"""
    candidates = [
        mask_folder / f"{image_path.stem}.png",
        mask_folder / f"{image_path.stem}.bmp",
        mask_folder / f"{image_path.stem}.jpg",
        mask_folder / f"{image_path.stem}.jpeg",
        mask_folder / f"{image_path.stem}.tif",
        mask_folder / f"{image_path.stem}.tiff",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def build_tasks(args):
    normal_dir = args.dataset / "ok"
    normal_images = list_images(normal_dir)

    if not normal_images:
        raise FileNotFoundError(f"没有在正常图目录找到图片：{normal_dir}")

    tasks = []

    for category in args.categories:
        # 每个异常类别只读取自己的 OK mask
        normal_mask_dir = args.mask_root / "okmask" / category
        normal_pairs = []

        for normal_path in normal_images:
            normal_mask = find_mask(normal_mask_dir, normal_path)
            if normal_mask is not None:
                normal_pairs.append((normal_path, normal_mask))

        missing_normal_masks = [
            p.name for p in normal_images
            if find_mask(normal_mask_dir, p) is None
        ]

        if missing_normal_masks:
            print(
                f"[警告] 类别 {category} 有 "
                f"{len(missing_normal_masks)} 张正常图缺少 mask，"
                f"这些图片不会参与该类别生成："
            )
            for name in missing_normal_masks:
                print(f"  - {name}")

        ref_dir = args.dataset / "ng" / category
        ref_mask_dir = args.mask_root / "ngmask" / category
        references = list_images(ref_dir)

        if not references:
            print(f"[警告] 类别 {category} 没有找到参考图：{ref_dir}")
            continue

        for reference_path in references:
            reference_mask = find_mask(ref_mask_dir, reference_path)
            if reference_mask is None:
                print(
                    f"[跳过参考图] 缺少 mask：{reference_path.name} "
                    f"(查找目录：{ref_mask_dir})"
                )
                continue

            for normal_path, normal_mask in normal_pairs:
                output_path = (
                    args.output / category /
                    f"{normal_path.stem}__{category}__{reference_path.stem}.png"
                )
                tasks.append({
                    "normal": normal_path,
                    "normal_mask": normal_mask,
                    "reference": reference_path,
                    "reference_mask": reference_mask,
                    "category": category,
                    "output": output_path,
                })

    if args.limit_per_category > 0:
        limited = []
        counts = {category: 0 for category in args.categories}
        for task in tasks:
            category = task["category"]
            if counts[category] < args.limit_per_category:
                limited.append(task)
                counts[category] += 1
        tasks = limited

    if args.limit > 0:
        tasks = tasks[:args.limit]

    return tasks


def append_log(csv_path: Path, row):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def open_image(path: Path, mode: str):
    # copy() 确保文件关闭后，图像数据仍然有效
    with Image.open(path) as image:
        return image.convert(mode).copy()




def show_comparison(normal_image, normal_mask, result_image,
                    normal_path, output_path):
    """保存 OK 原图、Mask 和生成异常图的三列对比图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    images = [normal_image, normal_mask, result_image]
    titles = [
        f"OK Original: {normal_path.name}",
        "OK Mask",
        f"Generated: {output_path.name}",
    ]

    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image, cmap="gray" if image.mode == "L" else None)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.tight_layout()

    preview_dir = output_path.parent / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview_path = preview_dir / output_path.name

    fig.savefig(preview_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[三图对比已保存] {preview_path}")

def main():
    args = parse_args()

    if args.limit_per_category < 0 or args.limit < 0:
        raise ValueError("--limit-per-category 和 --limit 不能为负数")

    tasks = build_tasks(args)
    print(f"\n检查完成，共找到 {len(tasks)} 个有效生成组合。")

    if not tasks:
        print(
            "没有可执行任务。请检查 dataset 和 mask_results 的目录结构、"
            "文件名是否对应。"
        )
        return 1

    for index, task in enumerate(tasks, 1):
        print(
            f"[任务 {index}/{len(tasks)}] {task['category']} | "
            f"{task['normal'].name} + {task['reference'].name}"
        )

    if args.dry_run:
        print("\n当前为 dry-run 模式，没有加载模型，也没有生成图片。")
        return 0

    # 延迟导入：dry-run 时不加载模型。
    # app_edit_anomaly_mask.py 在模块导入时会加载一次 SD 模型，
    # 但其 Gradio launch 受 __main__ 保护，不会在这里启动 WebUI。
    print("\n正在导入原始 O2MAG 推理模块并加载模型……")
    try:
        from app_edit_anomaly_mask import generate_anomaly
        import torch
    except Exception:
        print("[致命错误] 导入 app_edit_anomaly_mask 失败：")
        traceback.print_exc()
        return 2

    csv_path = args.output / "inference_log.csv"
    args.output.mkdir(parents=True, exist_ok=True)

    success_count = 0
    failed_count = 0
    skipped_count = 0
    total_start = time.time()

    for index, task in enumerate(tasks, 1):
        output_path = task["output"]
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.exists() and not args.no_resume:
            print(f"\n[{index}/{len(tasks)}] [跳过] 已存在：{output_path}")
            skipped_count += 1
            continue

        category = task["category"]
        config = CATEGORY_CONFIG[category]
        start_time = time.time()

        print(
            f"\n[{index}/{len(tasks)}] 开始生成：{category}\n"
            f"  正常图：{task['normal']}\n"
            f"  参考图：{task['reference']}\n"
            f"  输出：  {output_path}"
        )

        status = "failed"
        message = ""
        normal_image = reference_image = None
        normal_mask = reference_mask = None
        result_image = None

        try:
            normal_image = open_image(task["normal"], "RGB")
            reference_image = open_image(task["reference"], "RGB")
            normal_mask = open_image(task["normal_mask"], "L")
            reference_mask = open_image(task["reference_mask"], "L")

            # 空掩码检查：避免无效 mask 进入扩散模型
            import numpy as np

            normal_mask_pixels = np.asarray(normal_mask)
            reference_mask_pixels = np.asarray(reference_mask)

            if not np.any(normal_mask_pixels > 0):
                raise ValueError(
                    f"正常图掩码为空，请检查文件：{task['normal_mask']}"
                )

            if not np.any(reference_mask_pixels > 0):
                raise ValueError(
                    f"参考异常掩码为空，请检查文件：{task['reference_mask']}"
                )

            result_image, message = generate_anomaly(
                normal_image=normal_image,
                reference_image=reference_image,
                normal_mask=normal_mask,
                reference_mask=reference_mask,
                target_prompt=config["prompt"],
                focus_word=config["focus_word"],
                self_start=args.self_start,
                self_end=args.self_end,
                cross_start=args.cross_start,
                cross_end=args.cross_end,
                start_layer=args.start_layer,
                end_layer=args.end_layer,
                ref_prompt=args.ref_prompt,
                src_prompt=args.src_prompt,
            )

            if result_image is None:
                raise RuntimeError(str(message))

            # 先写临时文件，保存成功后再原子替换正式文件
            temp_path = output_path.with_name(output_path.stem + ".tmp.png")
            result_image.save(temp_path, format="PNG")
            temp_path.replace(output_path)

            # 展示 OK 原图、OK Mask 和生成异常图
            show_comparison(
                normal_image,
                normal_mask,
                result_image,
                task["normal"],
                output_path,
            )

            status = "success"
            success_count += 1
            print(f"[成功] {output_path} | {message}")

        except Exception as exc:
            failed_count += 1
            message = f"{type(exc).__name__}: {exc}"
            print(f"[失败] {message}")
            traceback.print_exc()

        finally:
            elapsed = time.time() - start_time
            append_log(csv_path, {
                "normal_image": str(task["normal"]),
                "reference_image": str(task["reference"]),
                "category": category,
                "output_image": str(output_path),
                "status": status,
                "message": message,
                "elapsed_seconds": f"{elapsed:.2f}",
            })

            for image in (
                normal_image, reference_image, normal_mask,
                reference_mask, result_image
            ):
                if image is not None:
                    try:
                        image.close()
                    except Exception:
                        pass

            del normal_image, reference_image, normal_mask
            del reference_mask, result_image
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    total_elapsed = time.time() - total_start
    print("\n========== 批量推理结束 ==========")
    print(f"总任务数：{len(tasks)}")
    print(f"成功：{success_count}")
    print(f"失败：{failed_count}")
    print(f"跳过：{skipped_count}")
    print(f"总耗时：{total_elapsed / 60:.1f} 分钟")
    print(f"日志文件：{csv_path}")
    print(f"结果目录：{args.output}")
    return 0 if failed_count == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
