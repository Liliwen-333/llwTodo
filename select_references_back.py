#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

ANOMAGIC_DIR = Path("/home/kpl-1104/disk1/sky/Anomagic")
sys.path.insert(0, str(ANOMAGIC_DIR))

import Anomagic_gen as ag


# 固定数据路径
ROOT = Path("/home/kpl-1104/disk1/llw/O2MAG-main/VN_20261119")
OK_DIR = ROOT / "ok"
OUTPUT_IMAGE_DIR = ROOT / "reference_anomaly"
OUTPUT_MASK_DIR = ROOT / "reference_mask"
OUTPUT_OKMASK_DIR = ROOT / "okmask"
REPORT_PATH = ROOT / "reference_selection_report.json"


def resolve_mask_path(raw_path, json_path):
    """解析 JSON 中记录的 mask_path。"""
    path = Path(str(raw_path)).expanduser()

    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [
            json_path.parent / path,
            ANOMAGIC_DIR / path,
            ROOT / path,
        ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return None


def load_okmask_candidates(json_file, okmask_defects):
    """从 merged_datasets JSON 中按 defect_name 筛选 OK Mask。"""
    json_path = Path(json_file)

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    records = data.get("datasets", [])
    candidates = []
    seen = set()

    requested = {
        str(defect).strip().lower()
        for defect in (okmask_defects or [])
    }

    for record in records:
        if not isinstance(record, dict):
            continue

        defect_name = record.get("defect_name")
        record_defect_names = (
            defect_name if isinstance(defect_name, list) else [defect_name]
        )
        record_defect_names = {
            str(x).strip().lower()
            for x in record_defect_names if x is not None
        }

        if requested and not requested.intersection(record_defect_names):0
        continue

        raw_path = record.get("mask_path")
        if not raw_path:
            continue

        mask_path = resolve_mask_path(raw_path, json_path)
        if mask_path is None or mask_path in seen:
            continue

        try:
            with Image.open(mask_path) as image:
                width, height = image.size
                if width <= 0 or height <= 0:
                    continue
                ratio = width / height
        except Exception:
            continue

        seen.add(mask_path)
        candidates.append({
            "record": record,
            "mask_path": mask_path,
            "aspect_ratio": ratio,
        })

    return candidates


def unique_output_path(directory, filename):
    """若文件名已存在，自动增加编号，避免覆盖旧文件。"""
    target = directory / filename
    if not target.exists():
        return target

    stem = target.stem
    suffix = target.suffix
    index = 1

    while True:
        candidate = directory / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def main():
    parser = argparse.ArgumentParser(
        description="随机选择一张OK图，并筛选宽高比最接近的异常参考图"
    )

    parser.add_argument(
        "--merged_datasets",
        default="/home/kpl-1104/disk1/sky/datasets/merged_ad_datasets2.json"
    )
    parser.add_argument("--anomaly_image_base", default=None)
    parser.add_argument("--dataset", nargs="*", default=None)
    parser.add_argument("--category", nargs="*", default=None)
    parser.add_argument("--defect_name", nargs="*", default=None)
    parser.add_argument("--defect_count", type=int, default=100)
    parser.add_argument(
        "--defect_size_in_512x512",
        nargs=2,
        type=int,
        default=None
    )
    parser.add_argument("--select_ref_num", type=int, default=5)
    parser.add_argument(
        "--okmask_defect",
        nargs="+",
        default=None,
        help="独立指定 OK Mask 类别，例如 blackpoint whitepoint crack"
    )
    parser.add_argument(
        "--select_okmask_num",
        type=int,
        default=5,
        help="选择的 OK Mask 数量"
    )

    args = parser.parse_args()

    if args.select_ref_num <= 0:
        parser.error("--select_ref_num 必须大于0")

    if args.select_okmask_num <= 0:
        parser.error("--select_okmask_num 必须大于0")

    # 1. 从 OK 文件夹中随机选择一张图片
    if not OK_DIR.is_dir():
        parser.error(f"OK目录不存在：{OK_DIR}")

    ok_images = sorted(
        p for p in OK_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in ag.IMAGE_EXTENSIONS
    )

    if not ok_images:
        parser.error(f"OK目录中没有支持的图片：{OK_DIR}")

    normal_path = random.choice(ok_images)

    with Image.open(normal_path) as image:
        normal_size = image.size

    normal_ratio = normal_size[0] / normal_size[1]

    print("\n========== 随机选择的OK图片 ==========")
    print(f"图片：{normal_path}")
    print(f"尺寸：{normal_size}")
    print(f"宽高比：{normal_ratio:.6f}")

    # 2. 从 JSON 中独立筛选 OK Mask
    okmask_candidates = load_okmask_candidates(
        args.merged_datasets,
        args.okmask_defect
    )

    ranked_okmasks = sorted(
        okmask_candidates,
        key=lambda item: abs(item["aspect_ratio"] - normal_ratio)
    )

    selected_okmasks = ranked_okmasks[:args.select_okmask_num]

    if not selected_okmasks:
        raise RuntimeError(
            "没有找到符合条件的 OK Mask，请检查 JSON 中的 category、mask_path "
            "以及 --okmask_defect 参数"
        )

    print("\\n========== OK Mask 筛选结果 ==========")
    print(f"符合条件的 OK Mask 总数：{len(okmask_candidates)}")
    print(f"最终选择数量：{len(selected_okmasks)}")
    print(f"筛选类别：{args.okmask_defect or '全部类别'}")

    # 3. 筛选符合条件的异常参考图
    references = ag.load_reference_library(
        args.merged_datasets,
        args.anomaly_image_base,
        datasets=args.dataset,
        categories=args.category,
        defect_names=args.defect_name,
        max_defect_count=args.defect_count,
        defect_size_range=args.defect_size_in_512x512,
    )

    # 3. 按宽高比差值从小到大排序，直接取最接近的5张
    ranked = sorted(
        references,
        key=lambda ref: abs(
            ag.reference_aspect_ratio(ref) - normal_ratio
        )
    )

    selected = ranked[:args.select_ref_num]

    if not selected:
        raise RuntimeError("没有找到符合条件的异常参考图")

    print("\n========== 参考图筛选结果 ==========")
    print(f"符合条件的参考图总数：{len(references)}")
    print(f"最终选择数量：{len(selected)}")

    # 4. 直接在 VN_20261119 下创建输出目录
    OUTPUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MASK_DIR.mkdir(parents=True, exist_ok=True)

    # 不清空原有 okmask，直接向其中添加本次筛选结果
    OUTPUT_OKMASK_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "normal_image": str(normal_path),
        "normal_size": list(normal_size),
        "normal_aspect_ratio": normal_ratio,
        "total_matched_references": len(references),
        "selected_count": len(selected),
        "selection_method": "Top-K closest aspect ratios",
        "references": [],
        "okmask_reference": {
            "total_matched": len(okmask_candidates),
            "selected_count": len(selected_okmasks),
            "selected_category": args.okmask_defect,
            "selection_method": "Top-K closest aspect ratios",
            "okmasks": []
        }
    }

    # 5. 复制异常图和对应 Mask
    for index, reference in enumerate(selected, start=1):
        record = reference["record"]
        source_image = reference["image_path"]
        source_mask = reference["mask_path"]

        image_name = (
            f"{index:03d}_{source_image.stem}"
            f"{source_image.suffix.lower()}"
        )
        mask_name = (
            f"{index:03d}_{source_image.stem}_mask"
            f"{source_mask.suffix.lower()}"
        )

        target_image = OUTPUT_IMAGE_DIR / image_name
        target_mask = OUTPUT_MASK_DIR / mask_name

        shutil.copy2(source_image, target_image)
        shutil.copy2(source_mask, target_mask)

        ratio = ag.reference_aspect_ratio(reference)
        difference = abs(ratio - normal_ratio)

        item = {
            "index": index,
            "dataset": record.get("dataset"),
            "category": record.get("category"),
            "defect_name": record.get("defect_name"),
            "defect_count": record.get("defect_count"),
            "defect_size_in_512x512": record.get(
                "defect_size_in_512x512"
            ),
            "aspect_ratio": ratio,
            "aspect_ratio_difference": difference,
            "source_image": str(source_image),
            "source_mask": str(source_mask),
            "saved_image": str(target_image),
            "saved_mask": str(target_mask)
        }

        report["references"].append(item)

        print(f"\n[{index}/{len(selected)}] {source_image.name}")
        print(f"  数据集：{record.get('dataset')}")
        print(f"  缺陷类别：{record.get('defect_name')}")
        print(f"  宽高比：{ratio:.6f}")
        print(f"  差值：{difference:.6f}")

    # 6. 复制本次筛选出的 OK Mask，不删除目录中的旧文件
    for index, item in enumerate(selected_okmasks, start=1):
        source_mask = item["mask_path"]
        record = item["record"]

        filename = f"{index:03d}_{source_mask.name}"
        target_mask = unique_output_path(
            OUTPUT_OKMASK_DIR,
            filename
        )

        shutil.copy2(source_mask, target_mask)

        ratio = item["aspect_ratio"]
        difference = abs(ratio - normal_ratio)

        report["okmask_reference"]["okmasks"].append({
            "index": index,
            "category": record.get("category"),
            "source_mask": str(source_mask),
            "saved_mask": str(target_mask),
            "aspect_ratio": ratio,
            "aspect_ratio_difference": difference
        })

        print(f"\\n[OK Mask {index}/{len(selected_okmasks)}] {source_mask.name}")
        print(f"  类别：{record.get('category')}")
        print(f"  宽高比：{ratio:.6f}")
        print(f"  差值：{difference:.6f}")
        print(f"  保存位置：{target_mask}")

    # 7. 保存筛选报告
    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print("\n========== 筛选完成 ==========")
    print(f"随机选择的OK图：{normal_path}")
    print(f"异常参考图：{OUTPUT_IMAGE_DIR}")
    print(f"对应Mask：{OUTPUT_MASK_DIR}")
    print(f"筛选出的OK Mask：{OUTPUT_OKMASK_DIR}")
    print(f"筛选报告：{REPORT_PATH}")
    print("没有执行异常生成。")


if __name__ == "__main__":
    main()
