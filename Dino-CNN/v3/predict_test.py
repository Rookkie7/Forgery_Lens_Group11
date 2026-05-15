import os
import torch
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from PIL import Image
from pycocotools import mask as mask_utils
from scipy.ndimage import binary_fill_holes
from models import DinoSegmenter

# --- 1. 参数与路径配置 ---
DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
MODEL_WEIGHTS = "model_seg_fpn_v1.pt"
TEST_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Test/Image"
SAVE_CSV_NAME = "submission.csv"

IMG_SIZE = 518
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. 针对 AIGC 优化的阈值 ---
BEST_THR = 0.5  # 稍微提高阈值以过滤 AIGC 低分噪点
BEST_MIN_AREA = 300  # AIGC 伪造通常有一定面积，加大过滤


# --- 3. 工具函数 ---
def mask_to_rle(binary_mask: np.ndarray) -> str:
    if binary_mask is None or np.sum(binary_mask) == 0:
        return ""
    mask_fortran = np.asfortranarray(binary_mask.astype(np.uint8))
    rle = mask_utils.encode(mask_fortran)
    return rle['counts'].decode('ascii')


@torch.no_grad()
def inference_with_tta(pil_img, model):
    """ 2-Way TTA (Original + Flip) 全局推理 """
    w_orig, h_orig = pil_img.size
    img_resized = pil_img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    img_np = np.array(img_resized)

    # 准备 batch: [原图, 水平翻转]
    img_flip = np.flip(img_np, axis=1).copy()
    batch_np = np.stack([img_np, img_flip])  # (2, 518, 518, 3)

    x = torch.from_numpy(batch_np).float().permute(0, 3, 1, 2).to(DEVICE) / 255.0

    # 模型推理
    logits = model.forward_seg(x)  # (2, 1, 518, 518)
    probs = torch.sigmoid(logits).cpu().numpy()

    # 翻转回来并融合
    p_orig = probs[0, 0]
    p_flip = np.flip(probs[1, 0], axis=1)

    merged_prob = (p_orig + p_flip) / 2.0

    # 插值回原始尺寸
    return cv2.resize(merged_prob, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)


def post_process(prob):
    """ 连贯性后处理 """
    # 1. 稍微平滑，消除 AIGC 内部抖动
    prob = cv2.GaussianBlur(prob, (5, 5), 0)

    # 2. 二值化
    mask = (prob > BEST_THR).astype(np.uint8)

    # 3. 闭运算：连接可能存在的微小断裂
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 4. 连通域过滤
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    final_mask = np.zeros_like(mask)
    is_forged = 0

    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= BEST_MIN_AREA:
            final_mask[labels == i] = 1
            is_forged = 1

    if is_forged:
        final_mask = binary_fill_holes(final_mask).astype(np.uint8)

    return is_forged, final_mask


# --- 4. 主循环 ---
def main():
    model = DinoSegmenter(DINO_PATH, IMG_SIZE).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.eval()

    test_files = [f for f in os.listdir(TEST_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    results = []

    print(f"🚀 开始 TTA 推理，共 {len(test_files)} 张图片...")
    for fname in tqdm(test_files):
        img_path = os.path.join(TEST_DIR, fname)
        try:
            pil_img = Image.open(img_path).convert("RGB")

            # 1. TTA 推理获取概率图
            prob = inference_with_tta(pil_img, model)

            # 2. 连贯性后处理
            is_forged, final_mask = post_process(prob)

            # 3. 编码结果
            rle_str = mask_to_rle(final_mask) if is_forged else ""

            results.append({
                "image_name": fname,
                "label": is_forged,
                "location": rle_str
            })
        except Exception as e:
            results.append({"image_name": fname, "label": 0, "location": ""})

    # 保存提交文件
    pd.DataFrame(results).to_csv(SAVE_CSV_NAME, index=False)
    print(f"✅ 结果已保存至 {SAVE_CSV_NAME}")


if __name__ == "__main__":
    main()