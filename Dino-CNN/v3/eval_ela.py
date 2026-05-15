import os
import torch
import cv2
import random
import numpy as np
import io
from tqdm import tqdm
from pathlib import Path
from PIL import Image, ImageChops, ImageEnhance
from sklearn.metrics import f1_score
from scipy.ndimage import binary_fill_holes
from models import DinoSegmenter


# --- 1. 配置 ---
class CONFIG:
    DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
    MODEL_WEIGHTS = "model_seg_fpn_v1.pt"
    AUTH_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/White/Image"
    FORG_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Image"
    MASK_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Mask"

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    IMG_SIZE = 518

    # 调优参数：为了连贯性
    THR = 0.55  # 基础概率阈值
    MIN_AREA = 300  # 过滤噪点面积
    ELA_QUALITY = 90  # ELA分析质量
    MORPH_KERNEL = 11  # 连贯性核心：扩张/闭运算核大小
    DEBUG_SAVE_DIR = "debug_coherent_results"


# --- 2. 核心辅助函数 ---

def get_ela_map(pil_img, quality=90):
    """ 计算 ELA (Error Level Analysis) 图，辅助定位压缩异常 """
    buf = io.BytesIO()
    pil_img.save(buf, format='JPEG', quality=quality)
    resaved = Image.open(io.BytesIO(buf.getvalue()))

    ela = ImageChops.difference(pil_img, resaved)
    extrema = ela.getextrema()
    max_diff = max([ex[1] for ex in extrema])
    scale = 255.0 / (max_diff + 1e-8)
    ela = ImageEnhance.Brightness(ela).enhance(scale)
    return ela


@torch.no_grad()
def get_model_prediction(pil_img, model):
    """ 全局推理 + TTA """
    img_resized = pil_img.resize((CONFIG.IMG_SIZE, CONFIG.IMG_SIZE), Image.LANCZOS)
    x = torch.from_numpy(np.array(img_resized)).float().permute(2, 0, 1).unsqueeze(0).to(CONFIG.DEVICE) / 255.0

    # TTA: 原图 + 水平翻转融合
    p1 = torch.sigmoid(model.forward_seg(x))
    p2 = torch.flip(torch.sigmoid(model.forward_seg(torch.flip(x, [3]))), [3])
    prob = ((p1 + p2) / 2.0).cpu().numpy()[0, 0]

    # 还原到原图尺寸
    prob_full = cv2.resize(prob, pil_img.size, interpolation=cv2.INTER_CUBIC)
    return prob_full


def post_process_coherent(prob):
    """ 强力形态学后处理，保证 Mask 连贯 """
    # 1. 基础分割
    mask = (prob > CONFIG.THR).astype(np.uint8)

    # 2. 闭运算 (Closing)：连接断裂的小块，消除孔洞
    kernel = np.ones((CONFIG.MORPH_KERNEL, CONFIG.MORPH_KERNEL), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 3. 连通域过滤：只保留真正显著的伪造块
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    final_mask = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= CONFIG.MIN_AREA:
            final_mask[labels == i] = 1

    # 4. 彻底填充孔洞
    if final_mask.any():
        final_mask = binary_fill_holes(final_mask).astype(np.uint8)
    return final_mask


# --- 3. 评测主程序 ---

def run_eval():
    os.makedirs(CONFIG.DEBUG_SAVE_DIR, exist_ok=True)
    model = DinoSegmenter(CONFIG.DINO_PATH, CONFIG.IMG_SIZE).to(CONFIG.DEVICE)
    model.load_state_dict(torch.load(CONFIG.MODEL_WEIGHTS, map_location=CONFIG.DEVICE))
    model.eval()

    # 抽取 100 张黑图，100 张白图
    all_forg = list(Path(CONFIG.FORG_DIR).glob("*.*"))
    all_auth = list(Path(CONFIG.AUTH_DIR).glob("*.*"))
    samples = [(p, 1) for p in random.sample(all_forg, 100)] + [(p, 0) for p in random.sample(all_auth, 100)]
    random.shuffle(samples)

    y_true_det, y_pred_det = [], []
    tp_p, fp_p, fn_p = 0, 0, 0
    saved_count = 0

    print(f"🚀 开始评估连贯性策略 (N=200)...")
    for img_path, label_gt in tqdm(samples):
        pil_img = Image.open(img_path).convert("RGB")
        w, h = pil_img.size

        # 1. 获取概率图与 ELA
        prob = get_model_prediction(pil_img, model)
        ela_img = get_ela_map(pil_img, CONFIG.ELA_QUALITY)

        # 2. 后处理生成 Mask
        mask = post_process_coherent(prob)
        is_forged_pred = 1 if mask.any() else 0

        # 3. 分类指标 (S_Det)
        y_true_det.append(label_gt)
        y_pred_det.append(is_forged_pred)

        # 4. 像素指标 (S_Loc)
        if label_gt == 1:
            gt_path = Path(CONFIG.MASK_DIR) / f"{img_path.stem}.png"
            gt = (cv2.imread(str(gt_path), 0) > 0).astype(np.uint8) if gt_path.exists() else np.zeros((h, w))
        else:
            gt = np.zeros((h, w), np.uint8)

        tp_p += np.sum((mask == 1) & (gt == 1))
        fp_p += np.sum((mask == 1) & (gt == 0))
        fn_p += np.sum((mask == 0) & (gt == 1))

        # 5. 可视化保存 (原图 | ELA | 概率热图 | 最终Mask)
        if label_gt == 1 and saved_count < 10:
            orig = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            ela_cv = cv2.cvtColor(np.array(ela_img), cv2.COLOR_RGB2BGR)
            heatmap = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
            mask_vis = cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

            # 拼接并缩小预览
            top = np.hstack([orig, ela_cv])
            bottom = np.hstack([heatmap, mask_vis])
            combined = np.vstack([top, bottom])
            combined = cv2.resize(combined, (1024, int(1024 * (2 * h) / (2 * w))))

            cv2.imwrite(f"{CONFIG.DEBUG_SAVE_DIR}/{img_path.stem}_comp.jpg", combined)
            saved_count += 1

    # --- 结算 ---
    s_det = f1_score(y_true_det, y_pred_det)
    s_loc = (2 * tp_p) / (2 * tp_p + fp_p + fn_p + 1e-8)

    print("\n" + "═" * 50)
    print(f"📊 评估结果 (连贯性策略)")
    print(f"✅ S_Det (分类 F1): {s_det:.4f}")
    print(f"✅ S_Loc (定位 F1): {s_loc:.4f}")
    print(f"📂 可视化结果已存至: {CONFIG.DEBUG_SAVE_DIR}")
    print("═" * 50)


if __name__ == "__main__":
    run_eval()