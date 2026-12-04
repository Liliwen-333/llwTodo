#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
O2MAG 数据集候选 mask 生成脚本
- OK mask：中心灰色圆形工件有效区域
- NG mask：在工件区域内，根据类别生成缺陷候选区域
- 同时保存二值 mask 和红色叠加预览
注意：NG mask 是自动候选结果，必须检查 preview，不应未经检查直接用于训练/推理。
"""
import argparse
from pathlib import Path
import cv2
import numpy as np

IMG_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"无法读取图片：{path}")
    return img


def find_disk_mask(gray):
    # 这组图的中心工件是灰色圆盘，外围为亮白区域和黑色背景。
    candidate = cv2.inRange(gray, 60, 180)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    if n <= 1:
        raise RuntimeError("没有找到灰色圆形工件区域")
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    disk = np.uint8(labels == idx) * 255

    # 填补小孔洞，并向内收缩，避免把工件边缘反光/过渡带当作缺陷。
    contours, _ = cv2.findContours(disk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(disk)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    filled = cv2.morphologyEx(
        filled, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    )
    # 收缩 8 px，mask 更保守；如需覆盖盘边缺陷，可调小到 2~4。
    inner = cv2.erode(
        filled,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
        iterations=1
    )
    return inner


def component_filter(binary, roi, min_area, max_area, min_len=0):
    binary = cv2.bitwise_and(binary, roi)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    out = np.zeros_like(binary)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if min_area <= area <= max_area and max(w, h) >= min_len:
            out[labels == i] = 255
    return out


def defect_mask(gray, roi, category):
    # 用中值背景估计消除缓慢变化的照明和盘面灰度，再提取局部亮/暗异常。
    # 51 px 核适合当前 2448x2048 图像；候选结果仍需目视确认。
    background = cv2.medianBlur(gray, 51)
    residual = gray.astype(np.int16) - background.astype(np.int16)
    inside = roi > 0
    vals = residual[inside]
    if vals.size == 0:
        return np.zeros_like(gray)

    if category == "blackpoint":
        # 暗点：比周围局部背景明显更暗
        threshold = max(5.0, float(np.percentile(np.abs(vals), 99.0)) * 0.35)
        binary = np.uint8((residual < -threshold) & inside) * 255
        binary = component_filter(binary, roi, min_area=3, max_area=2500)
        # 去掉零散单像素噪声，保留小点状区域
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
    elif category == "whitepoint":
        # 亮点：比周围局部背景明显更亮
        threshold = max(5.0, float(np.percentile(np.abs(vals), 99.0)) * 0.35)
        binary = np.uint8((residual > threshold) & inside) * 255

        # 5x5邻域聚合：保留邻域内至少有2个候选像素的位置
        neighbor_count = cv2.filter2D(
            (binary > 0).astype(np.uint8),
            cv2.CV_16U,
            np.ones((5, 5), dtype=np.uint8)
        )
        binary = np.uint8(
            (binary > 0) & (neighbor_count >= 2)
        ) * 255

        # 连接相邻候选像素，再筛选连通区域
        binary = cv2.dilate(
            binary,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1
        )
        binary = cv2.bitwise_and(binary, roi)
        binary = component_filter(
            binary, roi, min_area=3, max_area=2500
        )
    elif category == "crack":
        # 划痕可能同时包含亮边和暗边，因此提取局部高频响应的正负两侧。
        abs_res = np.abs(residual).astype(np.uint8)
        # 使用较低分位阈值产生候选，再通过细长结构筛选。
        threshold = max(5.0, float(np.percentile(abs_res[inside], 99.3)) * 0.45)
        binary = np.uint8((abs_res > threshold) & inside) * 255
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        binary = component_filter(binary, roi, min_area=5, max_area=18000, min_len=5)
    else:
        raise ValueError(category)

    # 轻微膨胀，给缺陷边缘留少量余量。
    if cv2.countNonZero(binary):
        binary = cv2.dilate(
            binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1
        )
        binary = cv2.bitwise_and(binary, roi)
    return binary


def save_preview(gray, mask, path):
    color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay = color.copy()
    overlay[mask > 0] = (0, 0, 255)
    blended = cv2.addWeighted(color, 0.68, overlay, 0.32, 0)
    cv2.imwrite(str(path), blended)


def process_folder(src_dir, mask_dir, preview_dir, category):
    files = sorted(p for p in src_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMG_EXTS)
    mask_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    for path in files:
        gray = read_gray(path)
        roi = find_disk_mask(gray)
        if category == "ok":
            mask = roi
        else:
            mask = defect_mask(gray, roi, category)

        out_mask = mask_dir / (path.stem + ".png")
        out_preview = preview_dir / (path.stem + "_overlay.jpg")
        cv2.imwrite(str(out_mask), mask)
        save_preview(gray, mask, out_preview)
        done += 1
        print(f"[{category}] {path.name} -> {out_mask.name}, mask_pixels={cv2.countNonZero(mask)}")
    print(f"完成：{category}，共处理 {done} 张")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--output", default="mask_results")
    args = parser.parse_args()

    root = Path(args.dataset)
    out = Path(args.output)

    process_folder(root / "ok", out / "okmask", out / "preview" / "ok", "ok")
    for category in ("crack", "blackpoint", "whitepoint"):
        src = root / "ng" / category
        if src.exists():
            process_folder(src, out / "ngmask" / category,
                           out / "preview" / category, category)

    print("\n候选 mask 已生成。先检查 mask_results/preview/ 下的叠加图。")
    print("确认无误后，再将 mask_results/okmask 和 mask_results/ngmask 合并到 dataset。")


if __name__ == "__main__":
    main()
