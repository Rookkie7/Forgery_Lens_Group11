import os
import torch
import cv2
import numpy as np
import random
from tqdm import tqdm
from pathlib import Path
from PIL import Image
from sklearn.metrics import f1_score
from models import DinoSegmenter

# --- 1. 配置与路径 ---
DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
MODEL_WEIGHTS = "model_seg_fpn_v1.pt"
AUTH_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/White/Image"
FORG_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Image"
MASK_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Mask"

IMG_SIZE = 518
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 2. 核心后处理函数 ---
def apply_strategy(prob, thr, min_area):
    mask = (prob > thr).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    refined_mask = np.zeros_like(mask)
    max_area = 0
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            refined_mask[labels == i] = 1
            if area > max_area: max_area = area

    is_forged = 1 if max_area >= min_area else 0
    return is_forged, refined_mask


@torch.no_grad()
def run_grid_search():
    # 加载模型
    model = DinoSegmenter(DINO_PATH, IMG_SIZE).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.eval()

    # 准备 200+200 采样数据
    all_auth = list(Path(AUTH_DIR).glob("*"))
    all_forg = list(Path(FORG_DIR).glob("*"))
    samples = [(p, 0) for p in random.sample(all_auth, 200)] + [(p, 1) for p in random.sample(all_forg, 200)]
    random.shuffle(samples)

    # 第一步：预计算所有图片的概率图 (Prob Maps) 和 GT，避免重复推理
    print("🚀 正在缓存概率图...")
    data_cache = []
    for img_path, label_gt in tqdm(samples):
        img_pil = Image.open(img_path).convert("RGB")
        w, h = img_pil.size
        img_t = torch.from_numpy(np.array(img_pil.resize((IMG_SIZE, IMG_SIZE))) / 255.).float().permute(2, 0,
                                                                                                        1).unsqueeze(
            0).to(DEVICE)

        prob = torch.sigmoid(model.forward_seg(img_t)).squeeze().cpu().numpy()
        prob = cv2.resize(prob, (w, h))

        gt_mask = None
        if label_gt == 1:
            m_path = Path(MASK_DIR) / f"{img_path.stem}.png"
            if m_path.exists():
                gt_mask = (cv2.imread(str(m_path), 0) > 0).astype(np.uint8)
        else:
            gt_mask = np.zeros((h, w), np.uint8)

        data_cache.append({"prob": prob, "gt": gt_mask, "label": label_gt})

    # 第二步：定义参数网格
    # 针对你的报告，重点搜寻 0.3-0.7 的阈值和更宽的面积过滤
    thr_range = [round(x, 2) for x in np.arange(0.3, 0.71, 0.05)]
    area_range = [1 , 20, 50, 100, 300]

    best_combined_f1 = -1
    best_params = {}

    print(f"🔍 开始搜索 {len(thr_range) * len(area_range)} 种组合...")

    for thr in thr_range:
        for area_val in area_range:
            y_true, y_pred = [], []
            tps, fps, fns = 0, 0, 0

            for item in data_cache:
                pred_label, pred_mask = apply_strategy(item["prob"], thr, area_val)
                y_true.append(item["label"])
                y_pred.append(pred_label)

                # 计算像素级统计
                if item["label"] == 1 or pred_label == 1:
                    tps += np.sum((pred_mask == 1) & (item["gt"] == 1))
                    fps += np.sum((pred_mask == 1) & (item["gt"] == 0))
                    fns += np.sum((pred_mask == 0) & (item["gt"] == 1))

            # 计算 S_Det 和 S_Loc
            s_det = f1_score(y_true, y_pred, zero_division=0)
            s_loc = (2 * tps) / (2 * tps + fps + fns + 1e-8)

            # 综合指标 (这里取二者均值，你也可以给 S_Loc 更高权重)
            combined = (s_det + s_loc) / 2

            if combined > best_combined_f1:
                best_combined_f1 = combined
                best_params = {"thr": thr, "area": area_val, "s_det": s_det, "s_loc": s_loc}
                print(f"⭐ 新组合: Thr={thr}, Area={area_val} -> Det={s_det:.4f}, Loc={s_loc:.4f}")

    print("\n" + "═" * 50)
    print("🏆 最佳参数搜索结果:")
    print(f"最佳阈值 (Threshold): {best_params['thr']}")
    print(f"最佳面积 (Min Area): {best_params['area']}")
    print(f"最终 S_Det: {best_params['s_det'] * 100:.2f}%")
    print(f"最终 S_Loc: {best_params['s_loc'] * 100:.2f}%")
    print("═" * 50)


if __name__ == "__main__":
    run_grid_search()