import os
import torch
import cv2
import numpy as np
import itertools
from tqdm import tqdm
from pathlib import Path
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

# 导入你定义的模型和数据集类
from models import DinoSegmenter
from dataset import ForgerySegDataset


# --- 1. 核心后处理策略函数 ---
def finalized_mask_strategy(prob, std_coef=1.2):
    """
    基于均值和标准差的动态阈值分割策略
    """
    mean_val = np.mean(prob)
    std_val = np.std(prob)

    # 动态阈值计算
    thr = mean_val + std_coef * std_val

    # 生成二值掩码
    mask = (prob > thr).astype(np.uint8)

    # 闭运算填补内部小洞
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return mask, thr


# --- 2. 配置路径 (参考你提供的 train.py) ---
DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
AUTH_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/White/Image"
FORG_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Image"
MASK_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Mask"
MODEL_WEIGHTS = "model_seg_fpn_v1.pt"  # 训练好的权重

IMG_SIZE = 518
BATCH_SIZE = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def run_grid_search():
    # --- Step A: 准备模型与数据 ---
    model = DinoSegmenter(DINO_PATH, IMG_SIZE).to(DEVICE)
    if os.path.exists(MODEL_WEIGHTS):
        model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
        print(f"✅ 已加载权重: {MODEL_WEIGHTS}")
    model.eval()

    # 划分出验证集 (保持与训练时一致的 random_state)
    auth_imgs = [str(p) for p in Path(AUTH_DIR).rglob("*") if p.suffix.lower() in ['.jpg', '.png', '.jpeg']]
    forg_imgs = [str(p) for p in Path(FORG_DIR).rglob("*") if p.suffix.lower() in ['.jpg', '.png', '.jpeg']]
    _, val_auth = train_test_split(auth_imgs, test_size=0.2, random_state=42)
    _, val_forg = train_test_split(forg_imgs, test_size=0.2, random_state=42)

    val_ds = ForgerySegDataset(val_auth, val_forg, MASK_DIR, IMG_SIZE, is_train=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # --- Step B: 预计算并缓存 Prob Maps ---
    # 缓存推理结果，避免网格搜索时重复跑模型
    print(f"🚀 Step B: 正在缓存 {len(val_ds)} 张图片的概率图...")
    cache = []

    for x, m_gt_batch in tqdm(val_loader):
        logits = model.forward_seg(x.to(DEVICE))
        probs = torch.sigmoid(logits).cpu().numpy()  # [B, 1, 518, 518]
        masks_gt = m_gt_batch.numpy()  # [B, 1, 518, 518]

        for b in range(probs.shape[0]):
            p_map = probs[b, 0]
            g_map = (masks_gt[b, 0] > 0).astype(np.uint8)
            # 记录该图原本是否为伪造
            is_forged_label = g_map.sum() > 0
            cache.append({"prob": p_map, "gt": g_map, "label": "forged" if is_forged_label else "authentic"})

    # --- Step C: 定义搜索范围 ---
    std_range = [round(x, 1) for x in np.arange(0.5, 3.1, 0.2)]  # 11个值
    area_range = [0, 50,100,200, 300, 500, 800]  # 6个值
    mean_range = [round(x, 2) for x in np.arange(0.15, 0.41, 0.05)]  # 6个值

    best_f1 = -1
    best_cfg = {}

    print(f"🔍 Step C: 开始在 {len(std_range) * len(area_range) * len(mean_range)} 种组合中搜索...")

    # --- Step D: 执行网格搜索 ---
    for s_coef in std_range:
        # 为当前 s_coef 预生成所有图片的初步 Mask 特征，减少重复计算
        item_features = []
        for item in cache:
            m_raw, _ = finalized_mask_strategy(item["prob"], std_coef=s_coef)
            area = int(m_raw.sum())
            # 如果面积为0，均值为0
            mean_in = float(item["prob"][m_raw == 1].mean()) if area > 0 else 0.0
            item_features.append({"mask": m_raw, "area": area, "mean_in": mean_in})

        for a_thr, m_thr in itertools.product(area_range, mean_range):
            f1_scores = []

            for i, item in enumerate(cache):
                feat = item_features[i]

                # 判定逻辑：只有面积和内部平均概率同时达标才认为是 forged
                is_forged_pred = (feat["area"] >= a_thr and feat["mean_in"] >= m_thr)

                # 生成预测结果 Mask
                m_pred = feat["mask"] if is_forged_pred else np.zeros_like(item["gt"])

                # 计算单图 F1
                # zero_division=1: 当 GT 和预测全为 0（真图判定正确）时，F1 为 1
                f1 = f1_score(item["gt"].flatten(), m_pred.flatten(),
                              zero_division=1 if item["label"] == "authentic" else 0)
                f1_scores.append(f1)

            avg_f1 = np.mean(f1_scores)

            if avg_f1 > best_f1:
                best_f1 = avg_f1
                best_cfg = {
                    "std_coef": s_coef,
                    "AREA_THR": a_thr,
                    "MEAN_THR": m_thr,
                    "Best_F1": avg_f1
                }
                print(f"⭐ New Best! F1: {avg_f1:.4f} | std:{s_coef}, area:{a_thr}, mean:{m_thr}")

    print("\n" + "=" * 40)
    print("🏆 网格搜索完成，最佳配置如下:")
    for k, v in best_cfg.items():
        print(f"   {k}: {v}")
    print("=" * 40)


if __name__ == "__main__":
    run_grid_search()