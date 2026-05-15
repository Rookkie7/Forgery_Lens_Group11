import os
import torch
import cv2
import numpy as np
from tqdm import tqdm
from pathlib import Path
import random
from sklearn.metrics import f1_score, confusion_matrix
from v3.models import DinoSegmenter

# --- 配置 ---
DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
MODEL_WEIGHTS = "./v3/model_seg_fpn_v1.pt"
IMG_SIZE = 518
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GLOBAL_THRESHOLD = 0.7  # 回归最原始的 0.5 阈值

# 数据路径
AUTH_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/White/Image"
FORG_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Image"
MASK_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Mask"


def calculate_pixel_stats(pred_mask, gt_mask):
    """计算像素级的 TP, FP, FN"""
    tp = np.sum((pred_mask == 1) & (gt_mask == 1))
    fp = np.sum((pred_mask == 1) & (gt_mask == 0))
    fn = np.sum((pred_mask == 0) & (gt_mask == 1))
    return tp, fp, fn


def run_baseline_eval():
    model = DinoSegmenter(DINO_PATH, IMG_SIZE).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.eval()

    # 随机采样
    auth_paths = random.sample(list(Path(AUTH_DIR).glob("*")), 200)
    forg_paths = random.sample(list(Path(FORG_DIR).glob("*")), 200)
    test_samples = [(p, 0) for p in auth_paths] + [(p, 1) for p in forg_paths]
    random.shuffle(test_samples)

    y_true, y_pred = [], []
    total_tp, total_fp, total_fn = 0, 0, 0

    print(f"基础评估启动：阈值={GLOBAL_THRESHOLD}，无后处理...")

    for img_path, true_label in tqdm(test_samples):
        img_orig = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
        h, w = img_orig.shape[:2]

        # 1. 纯净推理
        img_input = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        x = torch.from_numpy(img_input.astype(np.float32) / 255.).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model.forward_seg(x)
            prob = torch.sigmoid(logits).squeeze().cpu().numpy()

        prob_res = cv2.resize(prob, (w, h))
        mask = (prob_res > GLOBAL_THRESHOLD).astype(np.uint8)

        # 2. 分类判定 (只要图中有一个像素超过阈值就判为伪造)
        pred_label = 1 if prob_res.max() > GLOBAL_THRESHOLD else 0
        y_true.append(true_label)
        y_pred.append(pred_label)

        # 3. 像素级统计 (仅针对伪造组)
        if true_label == 1:
            gt_path = os.path.join(MASK_DIR, f"{img_path.stem}.png")
            if os.path.exists(gt_path):
                gt_mask = (cv2.imread(gt_path, 0) > 0).astype(np.uint8)
                tp, fp, fn = calculate_pixel_stats(mask, gt_mask)
                total_tp += tp
                total_fp += fp
                total_fn += fn

    # --- 计算指标 ---
    s_det = f1_score(y_true, y_pred) * 100
    s_loc = (2 * total_tp) / (2 * total_tp + total_fp + total_fn + 1e-7) * 100

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    print("\n" + "═" * 40)
    print(f"📊 基础基准报告 (Baseline)")
    print("─" * 40)
    print(f"S_Det (分类F1):   {s_det:.2f}")
    print(f"S_Loc (定位F1):   {s_loc:.2f}")
    print("─" * 40)
    print(f"【分类细节】")
    print(f"真图猜对(TN): {tn} | 真图误报(FP): {fp}")
    print(f"假图猜对(TP): {tp} | 假图漏检(FN): {fn}")
    print("═" * 40)


if __name__ == "__main__":
    run_baseline_eval()