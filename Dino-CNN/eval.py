import os
import torch
import cv2
import numpy as np
import pandas as pd
import json
from tqdm import tqdm
from pycocotools import mask as mask_utils
from pathlib import Path
import random
from sklearn.metrics import f1_score
from models import DinoSegmenter

# --- 配置 ---
DINO_PATH = "facebook/dinov2-large"
MODEL_WEIGHTS = "model_seg_final.pt"
IMG_SIZE = 518
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 门控与后处理参数 (参考 Kaggle 最佳实践)
AREA_THR = 200  # 面积阈值
MEAN_THR = 0.22  # 区域平均概率阈值
ALPHA_GRAD = 0.45  # Sobel 梯度融合权重

# 数据路径
AUTH_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/White/Image"
FORG_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Image"
MASK_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Mask"


def rle_encode(binary_mask):
    mask_fortran = np.asfortranarray(binary_mask.astype(np.uint8))
    rle_dict = mask_utils.encode(mask_fortran)
    if isinstance(rle_dict['counts'], bytes):
        rle_dict['counts'] = rle_dict['counts'].decode('utf-8')
    return json.dumps(rle_dict)


def enhanced_adaptive_mask(prob, alpha_grad=0.45):
    """
    核心启发：利用 Sobel 算子捕捉概率图的边缘突变
    """
    # 计算梯度
    gx = cv2.Sobel(prob, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(prob, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    grad_norm = grad_mag / (grad_mag.max() + 1e-6)

    # 融合原始概率与梯度特征
    enhanced = (1 - alpha_grad) * prob + alpha_grad * grad_norm
    enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)

    # 自适应阈值：均值 + 0.3倍标准差
    thr = np.mean(enhanced) + 0.3 * np.std(enhanced)
    mask = (enhanced > thr).astype(np.uint8)

    # 形态学精修
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask, thr


@torch.no_grad()
def predict_tta(model, img_rgb):
    """水平翻转 TTA 推理"""
    img_input = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    x = torch.from_numpy(img_input.astype(np.float32) / 255.).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    p1 = torch.sigmoid(model.forward_seg(x))
    p2 = torch.sigmoid(model.forward_seg(torch.flip(x, dims=[3])))
    p2 = torch.flip(p2, dims=[3])

    return ((p1 + p2) / 2.0).squeeze().cpu().numpy()


def calculate_metrics(pred_mask, gt_mask):
    tp = np.sum((pred_mask == 1) & (gt_mask == 1))
    fp = np.sum((pred_mask == 1) & (gt_mask == 0))
    fn = np.sum((pred_mask == 0) & (gt_mask == 1))
    return tp, fp, fn


def run_internal_test():
    model = DinoSegmenter(DINO_PATH, IMG_SIZE).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.eval()

    # 各抽 200 张
    auth_paths = random.sample(list(Path(AUTH_DIR).glob("*")), 200)
    forg_paths = random.sample(list(Path(FORG_DIR).glob("*")), 200)
    test_samples = [(p, 0) for p in auth_paths] + [(p, 1) for p in forg_paths]
    random.shuffle(test_samples)

    y_true, y_pred = [], []
    total_tp, total_fp, total_fn = 0, 0, 0
    results = []

    print(f"📊 启动专业级内部评测 (Sobel后处理 + TTA)...")
    for img_path, true_label in tqdm(test_samples):
        img_orig = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
        h, w = img_orig.shape[:2]

        # 1. TTA 推理获取概率图
        prob_map = predict_tta(model, img_rgb)

        # 2. Sobel 增强型后处理
        mask_small, _ = enhanced_adaptive_mask(prob_map, ALPHA_GRAD)

        # 3. 判定与门控
        area = int(mask_small.sum())
        mean_in = prob_map[mask_small == 1].mean() if area > 0 else 0.0

        is_forged = (area >= AREA_THR and mean_in >= MEAN_THR)
        pred_label = 1 if is_forged else 0

        y_true.append(true_label)
        y_pred.append(pred_label)

        # 4. 计算像素级指标 (仅针对 Black 组)
        mask_full = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
        if true_label == 1:
            gt_mask_path = os.path.join(MASK_DIR, f"{img_path.stem}.png")
            if os.path.exists(gt_mask_path):
                gt_mask = (cv2.imread(gt_mask_path, 0) > 0).astype(np.uint8)
                tp, fp, fn = calculate_metrics(mask_full, gt_mask)
                total_tp += tp
                total_fp += fp
                total_fn += fn

        results.append({
            "image_name": img_path.name,
            "label": pred_label,
            "location": rle_encode(mask_full) if is_forged else "authentic"
        })

    # --- 计算最终得分 ---
    s_det = f1_score(y_true, y_pred) * 100
    s_loc = (2 * total_tp) / (2 * total_tp + total_fp + total_fn + 1e-7) * 100
    # 假设解释文本暂得基础分
    s_exp = 60.0
    s_fin = 0.45 * s_det + 0.25 * s_loc + 0.3 * s_exp

    print("\n" + "═" * 40)
    print(f"🏅 内部评测报告 (Advanced)")
    print("─" * 40)
    print(f"S_Det (分类F1):   {s_det:.2f}")
    print(f"S_Loc (定位F1):   {s_loc:.2f}")
    print(f"S_Exp (解释预估): {s_exp:.2f}")
    print("─" * 40)
    print(f"🚀 综合总分 S_Fin: {s_fin:.2f}")
    print("═" * 40)


if __name__ == "__main__":
    run_internal_test()