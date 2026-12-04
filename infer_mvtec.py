#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import gc
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

PROMPTS = {
    "broken_large": (
        "a photo of a bottle with a large broken defect",
        "broken",
    ),
    "broken_small": (
        "a photo of a bottle with a small broken defect",
        "broken",
    ),
    "contamination": (
        "a photo of a bottle with contamination",
        "contamination",
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="O2MAG inference on MVTec AD"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("mvtec_anomaly_detection"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output_mvtec/bottle"),
    )
    parser.add_argument(
        "--category",
        default="bottle",
    )
    parser.add_argument(
        "--defects",
        nargs="+",
        default=None,
        help="指定异常类型，例如 --defects crack scratch",
    )
    parser.add_argument(
        "--limit-per-defect",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
    )
    parser.add_argument("--self-start", type=float, default=0.0)
    parser.add_argument("--self-end", type=float, default=0.10)
    parser.add_argument("--cross-start", type=float, default=0.40)
    parser.add_argument("--cross-end", type=float, default=0.80)
    parser.add_argument("--start-layer", type=int, default=9)
    parser.add_argument("--end-layer", type=int, default=16)
    return parser.parse_args()


def list_images(folder):
    if not folder.is_dir():
        return []
    return sorted(
        [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ],
        key=lambda p: p.name.lower(),
    )


def open_image(path, mode):
    with Image.open(path) as image:
        return image.convert(mode).copy()


def find_gt_mask(gt_dir, image_path):
    candidates = [
        gt_dir / f"{image_path.stem}_mask.png",
        gt_dir / f"{image_path.stem}.png",
        gt_dir / f"{image_path.stem}_mask.bmp",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def build_tasks(args):
    category_dir = args.dataset / args.category
    normal_dir = category_dir / "train" / "good"

    normal_images = list_images(normal_dir)
    if not normal_images:
        raise FileNotFoundError(
            f"没有找到正常训练图片：{normal_dir}"
        )

    # 固定使用排序第一张正常图，保证本轮实验可复现
    normal_path = normal_images[0]

    test_dir = category_dir / "test"
    gt_dir = category_dir / "ground_truth"

    tasks = []

    selected_defects = args.defects

    if selected_defects is None:
        selected_defects = [
            p.name for p in sorted(test_dir.iterdir())
            if p.is_dir() and p.name != "good"
        ]

    for defect in selected_defects:
        defect_dir = test_dir / defect
        references = list_images(defect_dir)

        if not references:
            print(f"[跳过] 没有异常图片：{defect_dir}")
            continue

        count = 0

        for reference_path in references:
            mask_path = find_gt_mask(
                gt_dir / defect,
                reference_path,
            )

            if mask_path is None:
                print(
                    f"[跳过] 找不到 Ground Truth："
                    f"{reference_path.name}"
                )
                continue

            output_path = (
                args.output / defect /
                f"{reference_path.stem}__{defect}.png"
            )

            tasks.append({
                "normal": normal_path,
                "reference": reference_path,
                "mask": mask_path,
                "defect": defect,
                "output": output_path,
            })

            count += 1
            if args.limit_per_defect > 0 and count >= args.limit_per_defect:
                break

    return tasks


def save_comparison(
    normal_image,
    normal_mask,
    reference_image,
    reference_mask,
    result_image,
    output_path,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(20, 5))

    images = [
        normal_image,
        normal_mask,
        reference_image,
        reference_mask,
        result_image,
    ]

    titles = [
        "Normal image",
        "Target mask",
        "Reference anomaly",
        "Ground truth mask",
        "Generated result",
    ]

    for ax, image, title in zip(axes, images, titles):
        ax.imshow(
            image,
            cmap="gray" if image.mode == "L" else None,
        )
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.tight_layout()

    preview_dir = output_path.parent / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    preview_path = preview_dir / output_path.name
    fig.savefig(preview_path, dpi=130, bbox_inches="tight")
    plt.close(fig)

    print(f"[对比图] {preview_path}")


def main():
    args = parse_args()

    if args.limit_per_defect < 0:
        raise ValueError("--limit-per-defect 不能为负数")

    tasks = build_tasks(args)

    print("\n========== MVTec 推理任务 ==========")
    print("数据集：", args.dataset.resolve())
    print("类别：", args.category)
    print("任务数量：", len(tasks))

    for i, task in enumerate(tasks, 1):
        print(f"\n任务 {i}/{len(tasks)}")
        print("异常类型：", task["defect"])
        print("正常图：", task["normal"])
        print("参考图：", task["reference"])
        print("Ground Truth：", task["mask"])
        print("输出：", task["output"])

    if not tasks:
        raise RuntimeError("没有找到有效任务")

    if args.dry_run:
        print("\nDry-run 完成，没有加载模型。")
        return

    print("\n正在加载 O2MAG 模型……")

    try:
        from app_edit_anomaly_mask import generate_anomaly
        import torch
    except Exception:
        traceback.print_exc()
        raise RuntimeError("O2MAG 模型导入失败")

    args.output.mkdir(parents=True, exist_ok=True)

    csv_path = args.output / "inference_log.csv"
    fields = [
        "defect",
        "normal_image",
        "reference_image",
        "mask",
        "output_image",
        "status",
        "message",
        "elapsed_seconds",
    ]

    success = 0
    failed = 0
    skipped = 0

    for index, task in enumerate(tasks, 1):
        output_path = task["output"]
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.exists() and not args.no_resume:
            print(f"\n[跳过] 已存在：{output_path}")
            skipped += 1
            continue

        normal_image = None
        reference_image = None
        normal_mask = None
        reference_mask = None
        result_image = None

        start_time = time.time()
        status = "failed"
        message = ""

        print(
            f"\n========== {index}/{len(tasks)} ==========\n"
            f"异常类型：{task['defect']}\n"
            f"参考图：{task['reference'].name}"
        )

        try:
            normal_image = open_image(task["normal"], "RGB")
            reference_image = open_image(task["reference"], "RGB")
            reference_mask = open_image(task["mask"], "L")

            # 第一轮受控实验：
            # 将参考图的 Ground Truth Mask 同时用于目标图和参考图
            normal_mask = reference_mask.copy()

            if not np.any(np.asarray(reference_mask) > 0):
                raise ValueError("Ground Truth Mask 为空")

            if normal_image.size != reference_image.size:
                raise ValueError(
                    f"正常图和参考图尺寸不同："
                    f"{normal_image.size} vs {reference_image.size}"
                )

            if normal_image.size != reference_mask.size:
                raise ValueError(
                    f"图像和 Mask 尺寸不同："
                    f"{normal_image.size} vs {reference_mask.size}"
                )

            defect_name = task["defect"].replace("_", " ")
            prompt = (
                f"a photo of a {args.category} with "
                f"{defect_name}"
            )
            focus_word = (
                "crack" if task["defect"] == "crack"
                else defect_name.split()[0]
            )

            result_image, message = generate_anomaly(
                normal_image=normal_image,
                reference_image=reference_image,
                normal_mask=normal_mask,
                reference_mask=reference_mask,
                target_prompt=prompt,
                focus_word=focus_word,
                self_start=args.self_start,
                self_end=args.self_end,
                cross_start=args.cross_start,
                cross_end=args.cross_end,
                start_layer=args.start_layer,
                end_layer=args.end_layer,
                ref_prompt="",
                src_prompt="",
            )

            if result_image is None:
                raise RuntimeError(str(message))

            temp_path = output_path.with_name(
                output_path.stem + ".tmp.png"
            )
            result_image.save(temp_path, format="PNG")
            temp_path.replace(output_path)

            save_comparison(
                normal_image,
                normal_mask,
                reference_image,
                reference_mask,
                result_image,
                output_path,
            )

            status = "success"
            success += 1
            print(f"[成功] {output_path}")
            print("[模型信息]", message)

        except Exception as exc:
            failed += 1
            message = f"{type(exc).__name__}: {exc}"
            print("[失败]", message)
            traceback.print_exc()

        finally:
            elapsed = time.time() - start_time

            write_header = (
                not csv_path.exists() or csv_path.stat().st_size == 0
            )

            with csv_path.open(
                "a", newline="", encoding="utf-8-sig"
            ) as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                if write_header:
                    writer.writeheader()

                writer.writerow({
                    "defect": task["defect"],
                    "normal_image": str(task["normal"]),
                    "reference_image": str(task["reference"]),
                    "mask": str(task["mask"]),
                    "output_image": str(output_path),
                    "status": status,
                    "message": message,
                    "elapsed_seconds": f"{elapsed:.2f}",
                })

            for image in [
                normal_image,
                reference_image,
                normal_mask,
                reference_mask,
                result_image,
            ]:
                if image is not None:
                    image.close()

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n========== 推理完成 ==========")
    print("成功：", success)
    print("失败：", failed)
    print("跳过：", skipped)
    print("日志：", csv_path.resolve())


if __name__ == "__main__":
    main()
