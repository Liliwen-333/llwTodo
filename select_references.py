#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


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

# DINOv3 配置
DEFAULT_DINO_MODEL = (
    "/home/kpl-1104/disk1/sky/models/"
    "dinov3-vitl16-pretrain-lvd1689m"
)
CROP_SIZE = 232
STRIDE = 116
PATCH_GRID_SIZE = 14
PATCH_COUNT = PATCH_GRID_SIZE * PATCH_GRID_SIZE
MASK_DEFECT_THRESHOLD = 0.05
DEFAULT_COVERAGE_THRESHOLD = 0.45
DEFAULT_SIMILARITY_WEIGHT = 0.65
DEFAULT_COVERAGE_WEIGHT = 0.35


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

        if requested and not requested.intersection(record_defect_names):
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




GEOMETRY_RATIO_MIN = 0.5
GEOMETRY_RATIO_MAX = 2.0


def calculate_model_size(image_size):
    """严格复现 app_edit_anomaly_mask.get_model_size 的尺寸计算。"""
    original_width, original_height = image_size
    if original_width <= 0 or original_height <= 0:
        raise ValueError(f"无效图像尺寸：{image_size}")

    max_pixels = 512 * 512
    max_side = 1024

    scale = min(
        1.0,
        math.sqrt(max_pixels / (original_width * original_height)),
        max_side / max(original_width, original_height)
    )

    target_width = max(
        8, int(round(original_width * scale / 8)) * 8
    )
    target_height = max(
        8, int(round(original_height * scale / 8)) * 8
    )

    while target_width * target_height > max_pixels:
        if target_width / original_width >= target_height / original_height:
            target_width -= 8
        else:
            target_height -= 8

    return target_width, target_height


def calculate_mask_geometry(mask_path, alignment_size, model_size):
    """
    模拟实际推理中的 Mask 预处理：
    1. NEAREST 对齐到对应原图尺寸；
    2. BOX 缩放到模型输入尺寸；
    3. 按像素值 > 0.0 二值化；
    4. 计算归一化面积和前景包围框宽高。
    """
    with Image.open(mask_path) as image:
        mask = image.convert("L")

    if mask.size != alignment_size:
        mask = mask.resize(
            alignment_size, Image.Resampling.NEAREST
        )

    mask = mask.resize(model_size, Image.BOX)
    arr = np.asarray(mask) > 0

    ys, xs = np.where(arr)
    if len(xs) == 0:
        return None

    model_width, model_height = model_size

    bbox_width = int(xs.max() - xs.min() + 1)
    bbox_height = int(ys.max() - ys.min() + 1)

    return {
        "area_ratio": float(arr.mean()),
        "bbox_width_ratio": float(bbox_width / model_width),
        "bbox_height_ratio": float(bbox_height / model_height),
        "foreground_pixels": int(arr.sum()),
        "bbox_width_pixels": bbox_width,
        "bbox_height_pixels": bbox_height,
        "model_size": list(model_size),
    }



def calculate_mask_morphology(mask_path, alignment_size, model_size):
    """
    按实际推理流程预处理 OK Mask，并计算形态特征。

    特征：
    1. 面积比例
    2. 连通域数量
    3. BBox 长宽比
    4. Solidity
    5. PCA 主轴细长度
    6. 主方向 cos(2θ)、sin(2θ)

    返回的 feature_vector 用于多样性选择。
    """
    with Image.open(mask_path) as image:
        mask = image.convert("L")

    if mask.size != alignment_size:
        mask = mask.resize(
            alignment_size,
            Image.Resampling.NEAREST,
        )

    mask = mask.resize(model_size, Image.Resampling.BOX)
    arr = (np.asarray(mask) > 0).astype(np.uint8)

    ys, xs = np.where(arr > 0)

    if len(xs) == 0:
        return None

    height, width = arr.shape
    foreground_pixels = int(len(xs))

    # 连通域数量
    component_count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            arr,
            connectivity=8,
        )
    )
    connected_components = max(0, int(component_count - 1))

    # 前景 BBox
    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())

    bbox_width = x_max - x_min + 1
    bbox_height = y_max - y_min + 1

    bbox_aspect_ratio = (
        max(bbox_width, bbox_height)
        / max(1, min(bbox_width, bbox_height))
    )

    # Solidity：前景像素面积 / 栅格化凸包面积
    # 对极细线状区域，直接使用 contourArea 可能得到 0。
    points = np.column_stack((xs, ys)).astype(np.int32)

    if len(points) == 1:
        hull_pixels = 1
    else:
        hull = cv2.convexHull(points.reshape(-1, 1, 2))
        hull_canvas = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(hull_canvas, hull, 1)
        hull_pixels = int(np.count_nonzero(hull_canvas))

    solidity = min(
        1.0,
        foreground_pixels / max(hull_pixels, 1),
    )

    # PCA：计算主轴方向与细长度
    coordinates = np.column_stack((xs, ys)).astype(np.float64)

    if len(coordinates) >= 2:
        centered = coordinates - coordinates.mean(axis=0, keepdims=True)
        covariance = np.cov(centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)

        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        lambda_max = max(float(eigenvalues[0]), 0.0)
        lambda_min = max(float(eigenvalues[1]), 0.25)

        # 次轴方差设置像素尺度下限，并限制最大细长度，
        # 避免单像素宽的线状 Mask 产生数百万的异常值。
        elongation = min(
            100.0,
            math.sqrt(lambda_max / lambda_min),
        )

        main_axis = eigenvectors[:, 0]
        theta = math.atan2(
            float(main_axis[1]),
            float(main_axis[0]),
        )

        direction_cos2 = math.cos(2.0 * theta)
        direction_sin2 = math.sin(2.0 * theta)
    else:
        elongation = 1.0
        direction_cos2 = 1.0
        direction_sin2 = 0.0

    area_ratio = foreground_pixels / float(width * height)

    # 对跨度较大的正数特征取 log，降低极端值的影响。
    feature_vector = [
        math.log(max(area_ratio, 1e-12)),
        math.log1p(connected_components),
        math.log(max(bbox_aspect_ratio, 1e-12)),
        float(solidity),
        math.log(max(elongation, 1e-12)),
        float(direction_cos2),
        float(direction_sin2),
    ]

    return {
        "area_ratio": float(area_ratio),
        "foreground_pixels": foreground_pixels,
        "connected_components": connected_components,
        "bbox_width": int(bbox_width),
        "bbox_height": int(bbox_height),
        "bbox_aspect_ratio": float(bbox_aspect_ratio),
        "solidity": float(solidity),
        "elongation": float(elongation),
        "direction_cos2": float(direction_cos2),
        "direction_sin2": float(direction_sin2),
        "model_size": [int(width), int(height)],
        "feature_vector": feature_vector,
    }


def normalize_morphology_features(items):
    """
    使用 5%～95% 分位数进行稳健归一化。
    避免极端 Mask 特征影响整体距离。
    """
    features = np.asarray(
        [item["morphology"]["feature_vector"] for item in items],
        dtype=np.float64,
    )

    lower = np.percentile(features, 5, axis=0)
    upper = np.percentile(features, 95, axis=0)

    ranges = upper - lower
    ranges[ranges < 1e-12] = 1.0

    normalized = (features - lower) / ranges
    normalized = np.clip(normalized, 0.0, 1.0)

    return normalized


def select_diverse_okmasks(items, select_num):
    """
    确定性 Greedy Farthest-Point 多样性选择。

    第一个样本：选择最接近整体特征中位数的候选。
    后续样本：选择距离已选集合最近距离最大的候选。

    不使用随机抽样。
    """
    if select_num <= 0 or not items:
        return []

    # 排序保证相同特征、相同距离时结果可复现。
    candidates = sorted(
        items,
        key=lambda item: str(item["mask_path"]),
    )

    features = normalize_morphology_features(candidates)

    # 第一个样本选取最接近整体中位数的候选。
    center = np.median(features, axis=0)
    center_distances = np.linalg.norm(
        features - center,
        axis=1,
    )

    first_index = int(np.argmin(center_distances))

    selected_indices = [first_index]
    selected_distances = [0.0]

    min_distances = np.linalg.norm(
        features - features[first_index],
        axis=1,
    )

    min_distances[first_index] = -1.0

    while len(selected_indices) < min(select_num, len(candidates)):
        next_index = int(np.argmax(min_distances))
        next_distance = float(min_distances[next_index])

        # 所有剩余候选都几乎相同时，不再重复选择。
        if next_distance <= 1e-12:
            break

        selected_indices.append(next_index)
        selected_distances.append(next_distance)

        distances_to_new = np.linalg.norm(
            features - features[next_index],
            axis=1,
        )

        min_distances = np.minimum(
            min_distances,
            distances_to_new,
        )

        min_distances[selected_indices] = -1.0

    selected = []

    for order, (index, distance) in enumerate(
        zip(selected_indices, selected_distances),
        start=1,
    ):
        item = candidates[index]
        item["diversity_selection"] = {
            "selection_order": order,
            "distance_to_selected_set": float(distance),
            "reason": (
                "最接近整体形态中心"
                if order == 1
                else "与已选样本的最小形态距离最大"
            ),
        }
        selected.append(item)

    return selected


def compare_mask_geometry(ok_geometry, reference_geometry):
    """返回 Reference/OK 的归一化几何比例；不满足阈值时返回 None。"""
    if ok_geometry is None or reference_geometry is None:
        return None

    ratios = {
        "area_ratio": (
            reference_geometry["area_ratio"]
            / max(ok_geometry["area_ratio"], 1e-12)
        ),
        "width_ratio": (
            reference_geometry["bbox_width_ratio"]
            / max(ok_geometry["bbox_width_ratio"], 1e-12)
        ),
        "height_ratio": (
            reference_geometry["bbox_height_ratio"]
            / max(ok_geometry["bbox_height_ratio"], 1e-12)
        ),
    }

    if not all(
        GEOMETRY_RATIO_MIN <= value <= GEOMETRY_RATIO_MAX
        for value in ratios.values()
    ):
        return None

    return ratios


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


def sliding_positions(length, crop_size=CROP_SIZE, stride=STRIDE):
    """生成滑动窗口起点，并确保覆盖图像最边缘。"""
    if length <= crop_size:
        return [0]

    positions = list(range(0, length - crop_size + 1, stride))
    last_position = length - crop_size

    if positions[-1] != last_position:
        positions.append(last_position)

    return positions


def load_dino_model(model_path, device):
    """加载 DINOv3，强制使用 FP32。"""
    print("\n========== 加载 DINOv3 ==========")
    print(f"模型路径：{model_path}")
    print(f"运行设备：{device}")
    print("推理精度：FP32")

    processor = AutoImageProcessor.from_pretrained(
        model_path,
        local_files_only=True,
    )
    model = AutoModel.from_pretrained(
        model_path,
        local_files_only=True,
    )
    model = model.to(device=device, dtype=torch.float32)
    model.eval()

    hidden_size = getattr(model.config, "hidden_size", None)
    num_register_tokens = getattr(model.config, "num_register_tokens", 4)

    print(f"特征维度：{hidden_size}")
    print(f"Register tokens：{num_register_tokens}")
    print("DINOv3 加载完成。")

    return processor, model, num_register_tokens


def extract_dino_features(
    image_path,
    processor,
    model,
    num_register_tokens,
    device,
    mask_path=None,
    batch_size=16,
):
    """
    使用 232x232 滑动窗口提取 DINOv3 Patch 特征。

    每个窗口经过 ImageProcessor 处理为模型输入尺寸。
    DINOv3 输出中跳过 1 个 CLS token 和 register tokens，
    保留 14x14=196 个空间 Patch。
    如果提供 Mask，则将 Mask 同步缩放到 14x14，
    缺陷占比大于 5% 的 Patch 不参与特征匹配。
    """
    with Image.open(image_path) as im:
        image = im.convert("RGB")

    width, height = image.size

    mask = None
    if mask_path is not None:
        with Image.open(mask_path) as mask_image:
            mask = mask_image.convert("L")
            if mask.size != image.size:
                print(
                    f"警告：Mask 尺寸 {mask.size} 与图像尺寸 {image.size} "
                    f"不一致，使用 NEAREST 对齐到图像尺寸。"
                )
                mask = mask.resize(image.size, Image.Resampling.NEAREST)

    xs = sliding_positions(width)
    ys = sliding_positions(height)

    image_tiles = []
    tile_valid_masks = []

    for y in ys:
        for x in xs:
            right = min(x + CROP_SIZE, width)
            bottom = min(y + CROP_SIZE, height)

            tile = image.crop((x, y, right, bottom))

            # 极端情况下图像尺寸不足 232，补齐为 232x232。
            if tile.size != (CROP_SIZE, CROP_SIZE):
                padded = Image.new("RGB", (CROP_SIZE, CROP_SIZE))
                padded.paste(tile, (0, 0))
                tile = padded

            image_tiles.append(tile)

            if mask is None:
                valid_patch_mask = np.ones(PATCH_COUNT, dtype=bool)
            else:
                mask_tile = mask.crop((x, y, right, bottom))
                if mask_tile.size != (CROP_SIZE, CROP_SIZE):
                    padded_mask = Image.new(
                        "L", (CROP_SIZE, CROP_SIZE), color=0
                    )
                    padded_mask.paste(mask_tile, (0, 0))
                    mask_tile = padded_mask

                # BOX 将像素区域平均到 14x14，得到每个 Patch 的缺陷占比。
                mask_patch = mask_tile.resize(
                    (PATCH_GRID_SIZE, PATCH_GRID_SIZE),
                    Image.Resampling.BOX,
                )
                defect_ratio = (
                    np.asarray(mask_patch, dtype=np.float32) / 255.0
                ).reshape(-1)

                # 缺陷占比 > 5% 的 Patch 排除。
                valid_patch_mask = (
                    defect_ratio <= MASK_DEFECT_THRESHOLD
                )

            tile_valid_masks.append(valid_patch_mask)

    feature_chunks = []
    prefix_tokens = 1 + int(num_register_tokens)

    for start in range(0, len(image_tiles), batch_size):
        batch_tiles = image_tiles[start:start + batch_size]
        batch_masks = tile_valid_masks[start:start + batch_size]

        inputs = processor(
            images=batch_tiles,
            return_tensors="pt",
        )
        pixel_values = inputs["pixel_values"].to(
            device=device,
            dtype=torch.float32,
        )

        with torch.inference_mode():
            outputs = model(pixel_values=pixel_values)
            hidden_states = outputs.last_hidden_state

            # 跳过 CLS token 和 register tokens。
            patch_tokens = hidden_states[:, prefix_tokens:, :]

            if patch_tokens.shape[1] != PATCH_COUNT:
                raise RuntimeError(
                    f"DINOv3 空间 Patch 数量异常："
                    f"得到 {patch_tokens.shape[1]}，预期 {PATCH_COUNT}。"
                    f"请检查模型输入尺寸和 token 结构。"
                )

            patch_tokens = F.normalize(patch_tokens.float(), p=2, dim=-1)

        for tile_index, valid_mask in enumerate(batch_masks):
            valid_tensor = torch.as_tensor(
                valid_mask,
                dtype=torch.bool,
                device=device,
            )
            selected_features = patch_tokens[tile_index][valid_tensor]

            if selected_features.numel() > 0:
                feature_chunks.append(selected_features)

        del inputs, pixel_values, outputs, hidden_states, patch_tokens

    if not feature_chunks:
        raise RuntimeError(
            f"图像没有可用于匹配的有效 Patch：{image_path}"
        )

    features = torch.cat(feature_chunks, dim=0)
    return features


def nearest_neighbor_scores(query_features, database_features, chunk_size=512):
    """
    对每个 query Patch，在 database 中寻找最大余弦相似度。
    特征已做 L2 normalize，因此矩阵乘法结果就是余弦相似度。
    分块计算，避免一次性创建过大的相似度矩阵。
    """
    if query_features.numel() == 0 or database_features.numel() == 0:
        raise ValueError("最近邻匹配输入特征为空。")

    result = []

    with torch.inference_mode():
        database_t = database_features.T.contiguous()

        for start in range(0, query_features.shape[0], chunk_size):
            query_chunk = query_features[start:start + chunk_size]
            similarities = torch.matmul(query_chunk, database_t)
            max_similarities = similarities.max(dim=1).values
            result.append(max_similarities)

    return torch.cat(result, dim=0)


def calculate_bidirectional_metrics(
    ng_features,
    ok_features,
    coverage_threshold,
):
    """计算 NG->OK、OK->NG 双向相似度、覆盖率和综合评分。"""
    ng_to_ok = nearest_neighbor_scores(ng_features, ok_features)
    ok_to_ng = nearest_neighbor_scores(ok_features, ng_features)

    ng_to_ok_mean = float(ng_to_ok.mean().item())
    ok_to_ng_mean = float(ok_to_ng.mean().item())

    ng_to_ok_coverage = float(
        (ng_to_ok >= coverage_threshold).float().mean().item()
    )
    ok_to_ng_coverage = float(
        (ok_to_ng >= coverage_threshold).float().mean().item()
    )

    bidirectional_similarity = (
        ng_to_ok_mean + ok_to_ng_mean
    ) / 2.0

    bidirectional_coverage = (
        ng_to_ok_coverage + ok_to_ng_coverage
    ) / 2.0

    final_score = (
        DEFAULT_SIMILARITY_WEIGHT * bidirectional_similarity
        + DEFAULT_COVERAGE_WEIGHT * bidirectional_coverage
    )

    return {
        "ng_to_ok_mean_similarity": ng_to_ok_mean,
        "ok_to_ng_mean_similarity": ok_to_ng_mean,
        "bidirectional_similarity": bidirectional_similarity,
        "ng_to_ok_coverage": ng_to_ok_coverage,
        "ok_to_ng_coverage": ok_to_ng_coverage,
        "bidirectional_coverage": bidirectional_coverage,
        "coverage_threshold": coverage_threshold,
        "similarity_weight": DEFAULT_SIMILARITY_WEIGHT,
        "coverage_weight": DEFAULT_COVERAGE_WEIGHT,
        "final_score": final_score,
        "ng_valid_patch_count": int(ng_features.shape[0]),
        "ok_valid_patch_count": int(ok_features.shape[0]),
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "使用 DINOv3 双向相似度和双向覆盖率筛选异常参考图；"
            "并从 Top-K 几何匹配候选中确定性选择形态多样的 OK Mask。"
        )
    )

    parser.add_argument(
        "--merged_datasets",
        default="/home/kpl-1104/disk1/sky/datasets/merged_ad_datasets2.json",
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
        default=None,
    )
    parser.add_argument("--select_ref_num", type=int, default=5)
    parser.add_argument(
        "--okmask_defect",
        nargs="+",
        default=None,
        help="独立指定 OK Mask 类别，例如 blackpoint whitepoint crack",
    )
    parser.add_argument(
        "--select_okmask_num",
        type=int,
        default=5,
        help="选择的 OK Mask 数量",
    )
    parser.add_argument(
        "--normal_image",
        type=str,
        default=None,
        help="指定本次使用的 OK 原图；不指定时按文件名排序选择第一张",
    )

    # DINOv3 参数
    parser.add_argument(
        "--dino_model_path",
        default=DEFAULT_DINO_MODEL,
        help="本地 DINOv3 模型目录",
    )
    parser.add_argument(
        "--dino_candidate_num",
        type=int,
        default=100,
        help="兼容旧命令的历史参数；当前所有几何合格的 Reference 均参与 DINOv3 评分",
    )
    parser.add_argument(
        "--coverage_threshold",
        type=float,
        default=DEFAULT_COVERAGE_THRESHOLD,
        help="计算覆盖率的相似度阈值，默认 0.45",
    )
    parser.add_argument(
        "--dino_batch_size",
        type=int,
        default=16,
        help="DINOv3 特征提取批大小",
    )

    args = parser.parse_args()

    if args.select_ref_num <= 0:
        parser.error("--select_ref_num 必须大于0")

    if args.select_okmask_num <= 0:
        parser.error("--select_okmask_num 必须大于0")

    if args.dino_candidate_num <= 0:
        parser.error("--dino_candidate_num 必须大于0")

    if not 0.0 <= args.coverage_threshold <= 1.0:
        parser.error("--coverage_threshold 必须在 0 到 1 之间")

    if args.dino_batch_size <= 0:
        parser.error("--dino_batch_size 必须大于0")

    # 1. 确定本次使用的 OK 原图
    if not OK_DIR.is_dir():
        parser.error(f"OK目录不存在：{OK_DIR}")

    ok_images = sorted(
        p for p in OK_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in ag.IMAGE_EXTENSIONS
    )

    if not ok_images:
        parser.error(f"OK目录中没有支持的图片：{OK_DIR}")

    if args.normal_image:
        normal_path = Path(args.normal_image).expanduser().resolve()
        if not normal_path.is_file():
            parser.error(f"指定的 OK 原图不存在：{normal_path}")
        if normal_path.suffix.lower() not in ag.IMAGE_EXTENSIONS:
            parser.error(f"指定文件不是支持的图像格式：{normal_path}")
    else:
        normal_path = ok_images[0].resolve()

    print(f"本次 OK 原图选择方式：{'命令行指定' if args.normal_image else '文件名排序后第一张'}")

    with Image.open(normal_path) as image:
        normal_size = image.size

    normal_ratio = normal_size[0] / normal_size[1]
    model_size = calculate_model_size(normal_size)

    print(f"模型输入尺寸：{model_size}")

    print("\n========== 本次使用的 OK 图片 ==========")
    print(f"图片：{normal_path}")
    print(f"尺寸：{normal_size}")
    print(f"宽高比：{normal_ratio:.6f}")

    # 2. 读取全部 OK Mask，计算几何特征和形态特征
    okmask_candidates = load_okmask_candidates(
        args.merged_datasets,
        args.okmask_defect,
    )

    if not okmask_candidates:
        raise RuntimeError(
            "没有找到符合条件的 OK Mask，请检查 JSON 中的 category、mask_path "
            "以及 --okmask_defect 参数"
        )

    all_valid_okmasks = []

    print("\\n========== 全量 OK Mask 特征计算 ==========")
    print(f"原始 OK Mask 数量：{len(okmask_candidates)}")

    for index, item in enumerate(okmask_candidates, start=1):
        try:
            geometry = calculate_mask_geometry(
                item["mask_path"],
                normal_size,
                model_size,
            )

            if geometry is None:
                print(f"[跳过] 几何预处理后为空：{item['mask_path']}")
                continue

            morphology = calculate_mask_morphology(
                item["mask_path"],
                normal_size,
                model_size,
            )

            if morphology is None:
                print(f"[跳过] 形态特征计算为空：{item['mask_path']}")
                continue

            item["geometry"] = geometry
            item["morphology"] = morphology
            all_valid_okmasks.append(item)

        except Exception as exc:
            print(
                f"[OK Mask 特征计算失败] {item.get('mask_path')}："
                f"{type(exc).__name__}: {exc}"
            )

        if index % 500 == 0 or index == len(okmask_candidates):
            print(
                f"进度：{index}/{len(okmask_candidates)}，"
                f"有效 OK Mask：{len(all_valid_okmasks)}"
            )

    if not all_valid_okmasks:
        raise RuntimeError(
            "全部 OK Mask 均无法完成几何和形态特征计算。"
        )

    # 此处不提前选择 OK Mask。
    # 等 DINOv3 Top-K Reference 确定后，再反向筛选可匹配候选。

    selected_okmasks = []

    print("\\n========== OK Mask 特征计算结果 ==========")
    print(f"符合条件的 OK Mask 总数：{len(okmask_candidates)}")
    print(f"有效 OK Mask 数量：{len(all_valid_okmasks)}")
    print(f"筛选类别：{args.okmask_defect or '全部类别'}")
    print("当前阶段：全部有效 OK Mask 参与几何匹配，暂不进行最终选择")

    # 3. 按原有 JSON 条件筛选异常参考图
    references = ag.load_reference_library(
        args.merged_datasets,
        args.anomaly_image_base,
        datasets=args.dataset,
        categories=args.category,
        defect_names=args.defect_name,
        max_defect_count=args.defect_count,
        defect_size_range=args.defect_size_in_512x512,
    )

    if not references:
        raise RuntimeError("没有找到符合条件的异常参考图")

    # 先按 OK Mask 与 Reference Mask 的实际几何尺寸进行过滤。
    geometry_compatible_references = []

    for reference in references:
        source_image = Path(reference["image_path"])
        source_mask = Path(reference["mask_path"])

        try:
            with Image.open(source_image) as image:
                reference_image_size = image.size

            reference_geometry = calculate_mask_geometry(
                source_mask,
                reference_image_size,
                model_size,
            )

            if reference_geometry is None:
                continue

            okmask_matches = {}
            for ok_item in all_valid_okmasks:
                ok_source = str(ok_item["mask_path"])
                ratios = compare_mask_geometry(
                    ok_item["geometry"],
                    reference_geometry,
                )
                if ratios is not None:
                    okmask_matches[ok_source] = ratios

            # 至少与一张有效 OK Mask 匹配，才进入 DINOv3 候选池。
            if okmask_matches:
                scored_candidate = dict(reference)
                scored_candidate["_geometry"] = reference_geometry
                scored_candidate["_okmask_matches"] = okmask_matches
                geometry_compatible_references.append(scored_candidate)

        except Exception as exc:
            print(
                f"[几何过滤跳过] {source_image.name}："
                f"{type(exc).__name__}: {exc}"
            )

    if not geometry_compatible_references:
        raise RuntimeError(
            "没有 Reference Mask 与全部有效 OK Mask 满足几何匹配条件。"
            "请检查 Mask，或评估是否需要调整几何阈值。"
        )

    # 所有几何合格的 Reference 都参与 DINOv3 评分，不再随机抽样。
    reference_pool = geometry_compatible_references

    print("\n========== Mask 几何预筛选 ==========")
    print(f"原始 Reference 数量：{len(references)}")
    print(f"几何匹配 Reference 数量：{len(geometry_compatible_references)}")
    print(f"进入 DINOv3 的全部合格候选数量：{len(reference_pool)}")
    print(
        f"几何比例阈值："
        f"{GEOMETRY_RATIO_MIN:.2f}～{GEOMETRY_RATIO_MAX:.2f}"
    )

    print("\n========== DINOv3 异常参考图筛选 ==========")
    print(f"符合 JSON 条件的参考图总数：{len(references)}")
    print(f"参与 DINOv3 排名的候选数：{len(reference_pool)}")
    print(f"覆盖率阈值：{args.coverage_threshold:.3f}")
    print(
        f"综合评分：{DEFAULT_SIMILARITY_WEIGHT:.2f} × 双向相似度"
        f" + {DEFAULT_COVERAGE_WEIGHT:.2f} × 双向覆盖率"
    )

    # 4. 加载 DINOv3，并提取目标 OK 图特征
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model, num_register_tokens = load_dino_model(
        args.dino_model_path,
        device,
    )

    print("\n========== 提取目标 OK 图特征 ==========")
    ok_features = extract_dino_features(
        image_path=normal_path,
        processor=processor,
        model=model,
        num_register_tokens=num_register_tokens,
        device=device,
        mask_path=None,
        batch_size=args.dino_batch_size,
    )
    print(f"OK 有效 Patch 数量：{ok_features.shape[0]}")

    # 5. 对每张候选异常参考图计算双向指标
    scored_references = []
    candidate_score_report = []

    for candidate_index, reference in enumerate(reference_pool, start=1):
        source_image = Path(reference["image_path"])
        source_mask = Path(reference["mask_path"])

        print(
            f"\n[{candidate_index}/{len(reference_pool)}] "
            f"计算：{source_image.name}"
        )

        try:
            ng_features = extract_dino_features(
                image_path=source_image,
                processor=processor,
                model=model,
                num_register_tokens=num_register_tokens,
                device=device,
                mask_path=source_mask,
                batch_size=args.dino_batch_size,
            )

            metrics = calculate_bidirectional_metrics(
                ng_features=ng_features,
                ok_features=ok_features,
                coverage_threshold=args.coverage_threshold,
            )

            scored_item = dict(reference)
            scored_item["dino_metrics"] = metrics
            scored_references.append(scored_item)

            record = reference["record"]
            candidate_score_report.append({
                "source_image": str(source_image),
                "source_mask": str(source_mask),
                "dataset": record.get("dataset"),
                "category": record.get("category"),
                "defect_name": record.get("defect_name"),
                **metrics,
            })

            print(
                f"  NG->OK：{metrics['ng_to_ok_mean_similarity']:.6f}"
                f" | OK->NG：{metrics['ok_to_ng_mean_similarity']:.6f}"
            )
            print(
                f"  双向相似度："
                f"{metrics['bidirectional_similarity']:.6f}"
            )
            print(
                f"  NG->OK覆盖率：{metrics['ng_to_ok_coverage']:.2%}"
                f" | OK->NG覆盖率：{metrics['ok_to_ng_coverage']:.2%}"
            )
            print(
                f"  双向覆盖率：{metrics['bidirectional_coverage']:.2%}"
                f" | 综合评分：{metrics['final_score']:.6f}"
            )

            del ng_features

        except Exception as exc:
            print(f"  跳过该候选，原因：{type(exc).__name__}: {exc}")
            candidate_score_report.append({
                "source_image": str(source_image),
                "source_mask": str(source_mask),
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })

    if not scored_references:
        raise RuntimeError(
            "所有异常参考图的 DINOv3 特征计算均失败，无法进行筛选。"
        )

    # 6. 按综合评分从高到低排序，选择 Top-K
    scored_references.sort(
        key=lambda item: item["dino_metrics"]["final_score"],
        reverse=True,
    )
    selected = scored_references[:args.select_ref_num]

    # 7. 根据最终 Top-K Reference 反向筛选可匹配的 OK Mask
    eligible_okmask_sources = set()

    for reference in selected:
        eligible_okmask_sources.update(
            reference.get("_okmask_matches", {}).keys()
        )

    eligible_okmasks = [
        item
        for item in all_valid_okmasks
        if str(item["mask_path"]) in eligible_okmask_sources
    ]

    if not eligible_okmasks:
        raise RuntimeError(
            "DINOv3 Top-K Reference 没有对应的有效 OK Mask，"
            "无法执行形态多样性选择。"
        )

    print("\\n========== Top-K 对应的 OK Mask 候选 ==========")
    print(f"全部有效 OK Mask：{len(all_valid_okmasks)}")
    print(f"能够匹配 Top-K Reference 的 OK Mask：{len(eligible_okmasks)}")

    # 只在最终可匹配候选中进行确定性形态多样性选择。
    selected_okmasks = select_diverse_okmasks(
        eligible_okmasks,
        args.select_okmask_num,
    )

    if not selected_okmasks:
        raise RuntimeError("形态多样性选择没有返回有效 OK Mask。")

    # 将 Top-K Reference 的匹配关系限制为最终选中的 OK Mask。
    selected_okmask_sources = {
        str(item["mask_path"])
        for item in selected_okmasks
    }

    for reference in selected:
        original_matches = reference.get("_okmask_matches", {})
        reference["_okmask_matches"] = {
            source_path: ratios
            for source_path, ratios in original_matches.items()
            if source_path in selected_okmask_sources
        }

    print("\\n========== OK Mask 形态多样性选择结果 ==========")
    print(f"可匹配候选数量：{len(eligible_okmasks)}")
    print(f"最终选择数量：{len(selected_okmasks)}")

    for item in selected_okmasks:
        morphology = item["morphology"]
        selection = item["diversity_selection"]

        print(
            f"第 {selection['selection_order']} 张："
            f"{Path(item['mask_path']).name}"
        )
        print(
            f"  面积比例：{morphology['area_ratio']:.6f}"
            f" | 连通域：{morphology['connected_components']}"
            f" | BBox长宽比：{morphology['bbox_aspect_ratio']:.4f}"
        )
        print(
            f"  Solidity：{morphology['solidity']:.4f}"
            f" | 细长度：{morphology['elongation']:.4f}"
        )
        print(
            f"  选择原因：{selection['reason']}"
            f" | 距离：{selection['distance_to_selected_set']:.6f}"
        )


    print("\n========== DINOv3 排名结果 ==========")
    for rank, item in enumerate(scored_references, start=1):
        metrics = item["dino_metrics"]
        print(
            f"{rank:03d}. {Path(item['image_path']).name} "
            f"| 双向相似度={metrics['bidirectional_similarity']:.6f} "
            f"| 双向覆盖率={metrics['bidirectional_coverage']:.2%} "
            f"| 综合评分={metrics['final_score']:.6f}"
        )

    print(f"\n最终选择数量：{len(selected)}")

    # 7. 创建输出目录
    OUTPUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MASK_DIR.mkdir(parents=True, exist_ok=True)

    # 不清空原有 okmask，直接向其中添加本次筛选结果。
    OUTPUT_OKMASK_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "normal_image": str(normal_path),
        "normal_size": list(normal_size),
        "normal_aspect_ratio": normal_ratio,
        "model_size": list(model_size),
        "geometry_config": {
            "method": "NEAREST alignment -> BOX resize -> threshold > 0",
            "ratio_definition": "reference_geometry / ok_geometry",
            "ratio_min": GEOMETRY_RATIO_MIN,
            "ratio_max": GEOMETRY_RATIO_MAX,
            "metrics": ["area_ratio", "width_ratio", "height_ratio"],
        },
        "total_matched_references": len(references),
        "dino_candidate_count": len(reference_pool),
        "dino_successful_candidate_count": len(scored_references),
        "selected_count": len(selected),
        "selection_method": "DINOv3 bidirectional similarity and coverage Top-K",
        "dino_config": {
            "model_path": str(args.dino_model_path),
            "precision": "FP32",
            "crop_size": CROP_SIZE,
            "stride": STRIDE,
            "processor_input_size": 224,
            "patch_grid": f"{PATCH_GRID_SIZE}x{PATCH_GRID_SIZE}",
            "mask_defect_threshold": MASK_DEFECT_THRESHOLD,
            "coverage_threshold": args.coverage_threshold,
            "similarity_weight": DEFAULT_SIMILARITY_WEIGHT,
            "coverage_weight": DEFAULT_COVERAGE_WEIGHT,
            "candidate_num": len(reference_pool),
            "candidate_selection": "all_geometry_compatible_references",
        },
        "candidate_scores": candidate_score_report,
        "references": [],
        "matched_pairs": [],
        "okmask_reference": {
            "total_matched": len(okmask_candidates),
            "selected_count": len(selected_okmasks),
            "eligible_count": len(eligible_okmasks),
            "selected_category": args.okmask_defect,
            "selection_method": "Top-K几何匹配候选中的确定性Greedy Farthest-Point形态多样性选择",
            "okmasks": [],
        },
    }

    # 8. 复制异常图和对应 Mask
    saved_reference_lookup = {}

    for index, reference in enumerate(selected, start=1):
        record = reference["record"]
        source_image = Path(reference["image_path"])
        source_mask = Path(reference["mask_path"])
        metrics = reference["dino_metrics"]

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
            **metrics,
            "source_image": str(source_image),
            "source_mask": str(source_mask),
            "saved_image": str(target_image),
            "saved_mask": str(target_mask),
            "geometry": reference.get("_geometry"),
        }

        report["references"].append(item)
        saved_reference_lookup[str(source_image)] = {
            "image": str(target_image),
            "mask": str(target_mask),
            "geometry": reference.get("_geometry"),
            "okmask_matches": reference.get("_okmask_matches", {}),
            "dino_final_score": metrics["final_score"],
        }

        print(f"\n[Top-{index}] {source_image.name}")
        print(f"  数据集：{record.get('dataset')}")
        print(f"  缺陷类别：{record.get('defect_name')}")
        print(
            f"  双向相似度："
            f"{metrics['bidirectional_similarity']:.6f}"
        )
        print(
            f"  双向覆盖率："
            f"{metrics['bidirectional_coverage']:.2%}"
        )
        print(f"  综合评分：{metrics['final_score']:.6f}")
        print(f"  保存图像：{target_image}")
        print(f"  保存 Mask：{target_mask}")

    # 9. 复制本次筛选出的 OK Mask，不删除目录中的旧文件
    saved_okmask_lookup = {}

    for index, item in enumerate(selected_okmasks, start=1):
        source_mask = item["mask_path"]
        record = item["record"]

        filename = f"{index:03d}_{source_mask.name}"
        target_mask = unique_output_path(
            OUTPUT_OKMASK_DIR,
            filename,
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
            "aspect_ratio_difference": difference,
            "geometry": item["geometry"],
            "morphology": item["morphology"],
            "diversity_selection": item["diversity_selection"],
        })

        saved_okmask_lookup[str(source_mask)] = {
            "mask": str(target_mask),
            "geometry": item["geometry"],
        }

        print(f"\n[OK Mask {index}/{len(selected_okmasks)}] {source_mask.name}")
        print(f"  类别：{record.get('category')}")
        print(f"  宽高比：{ratio:.6f}")
        print(f"  差值：{difference:.6f}")
        print(f"  保存位置：{target_mask}")

    # 10. 根据几何匹配结果建立唯一的推理配对清单
    pair_index = 0

    for ok_item in selected_okmasks:
        ok_source = str(ok_item["mask_path"])
        saved_ok = saved_okmask_lookup.get(ok_source)
        if saved_ok is None:
            continue

        for reference in selected:
            source_image = str(Path(reference["image_path"]))
            saved_ref = saved_reference_lookup.get(source_image)
            if saved_ref is None:
                continue

            ratios = saved_ref["okmask_matches"].get(ok_source)
            if ratios is None:
                continue

            pair_index += 1
            report["matched_pairs"].append({
                "pair_id": pair_index,
                "ok_mask": saved_ok["mask"],
                "reference_image": saved_ref["image"],
                "reference_mask": saved_ref["mask"],
                "ok_mask_source": ok_source,
                "reference_image_source": source_image,
                "geometry_ratios": ratios,
                "ok_geometry": saved_ok["geometry"],
                "reference_geometry": saved_ref["geometry"],
                "dino_final_score": saved_ref["dino_final_score"],
            })

    print("\n========== 合法生成配对 ==========")
    print(f"合法配对总数：{len(report['matched_pairs'])}")
    for pair in report["matched_pairs"]:
        print(
            f"Pair {pair['pair_id']:03d} | "
            f"OK Mask={Path(pair['ok_mask']).name} | "
            f"Reference={Path(pair['reference_image']).name} | "
            f"几何比例={pair['geometry_ratios']}"
        )

    if not report["matched_pairs"]:
        raise RuntimeError(
            "DINOv3 Top-K Reference 与选中的 OK Mask 没有形成合法配对。"
        )

    # 11. 保存筛选报告
    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print("\n========== 筛选完成 ==========")
    print(f"本次使用的OK图：{normal_path}")
    print(f"异常参考图：{OUTPUT_IMAGE_DIR}")
    print(f"对应Mask：{OUTPUT_MASK_DIR}")
    print(f"筛选出的OK Mask：{OUTPUT_OKMASK_DIR}")
    print(f"筛选报告：{REPORT_PATH}")
    print("没有执行异常生成。")


if __name__ == "__main__":
    main()
