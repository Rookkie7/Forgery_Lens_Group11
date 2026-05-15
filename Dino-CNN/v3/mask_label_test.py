import os
import torch
import cv2
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_fill_holes
from models import DinoSegmenter  # 确保 models.py 在同一目录下


# --- 1. 配置更新 ---
class CONFIG:
    DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
    MODEL_WEIGHTS = "model_seg_fpn_v1.pt"
    TEST_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Test/Image"
    SAVE_CSV_NAME = "submission_enhanced.csv"

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    IMG_SIZE = 518  # 模型训练时的输入尺寸
    WINDOW_SIZE = 518  # 滑动窗口大小
    STRIDE = 300  # 步长，越小重叠越多，精度越高但速度慢
    MAX_PROC_SIZE = 3000  # 限制最大处理尺寸防止 OOM

    # 后处理超参数
    MIN_MEAN_CONF = 0.19  # 硬阈值底线
    ALPHA_GRAD = 0.50  # 边缘增强权重
    MIN_PIXEL_SIZE = 100  # 过滤噪点面积


# --- 2. 增强型推理核心 ---

@torch.no_grad()
def predict_batch_tta(images_list, model):
    """ 实现 4-Way TTA (原图, 水平翻转, 垂直翻转, 180度旋转) """
    batch_np = np.stack(images_list)
    x = torch.from_numpy(batch_np).float().permute(0, 3, 1, 2) / 255.0
    x = x.to(CONFIG.DEVICE)

    # 1. 原图预测
    logits = model.forward_seg(x)
    pred = torch.sigmoid(logits)

    # 2. 水平翻转 (Flip H)
    pred_h = torch.flip(torch.sigmoid(model.forward_seg(torch.flip(x, [3]))), [3])
    # 3. 垂直翻转 (Flip V)
    pred_v = torch.flip(torch.sigmoid(model.forward_seg(torch.flip(x, [2]))), [2])
    # 4. 旋转180度 (Flip HV)
    pred_hv = torch.flip(torch.sigmoid(model.forward_seg(torch.flip(x, [2, 3]))), [2, 3])

    # 均值融合
    final_pred = (pred + pred_h + pred_v + pred_hv) / 4.0
    return final_pred.cpu().numpy()[:, 0, :, :]


def sliding_window_inference(pil_img, model):
    """ 密集滑动窗口推理逻辑 """
    w_orig, h_orig = pil_img.size
    img_np = np.array(pil_img)

    full_prob = np.zeros((h_orig, w_orig), dtype=np.float32)
    count_map = np.zeros((h_orig, w_orig), dtype=np.float32)

    crops, coords = [], []
    for y in range(0, h_orig, CONFIG.STRIDE):
        for x in range(0, w_orig, CONFIG.STRIDE):
            y_s = max(0, min(y, h_orig - CONFIG.WINDOW_SIZE))
            x_s = max(0, min(x, w_orig - CONFIG.WINDOW_SIZE))

            crop = img_np[y_s:y_s + CONFIG.WINDOW_SIZE, x_s:x_s + CONFIG.WINDOW_SIZE]
            # 处理边缘填充
            if crop.shape[0] != CONFIG.WINDOW_SIZE or crop.shape[1] != CONFIG.WINDOW_SIZE:
                pad_h = CONFIG.WINDOW_SIZE - crop.shape[0]
                pad_w = CONFIG.WINDOW_SIZE - crop.shape[1]
                crop = np.pad(crop, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')

            crops.append(crop)
            coords.append((y_s, x_s))

            # 批量预测以提高效率
            if len(crops) >= 8:
                preds = predict_batch_tta(crops, model)
                for p, (cy, cx) in zip(preds, coords):
                    full_prob[cy:cy + CONFIG.WINDOW_SIZE, cx:cx + CONFIG.WINDOW_SIZE] += p
                    count_map[cy:cy + CONFIG.WINDOW_SIZE, cx:cx + CONFIG.WINDOW_SIZE] += 1
                crops, coords = [], []

    # 处理最后一批
    if crops:
        preds = predict_batch_tta(crops, model)
        for p, (cy, cx) in zip(preds, coords):
            full_prob[cy:cy + CONFIG.WINDOW_SIZE, cx:cx + CONFIG.WINDOW_SIZE] += p
            count_map[cy:cy + CONFIG.WINDOW_SIZE, cx:cx + CONFIG.WINDOW_SIZE] += 1

    return full_prob / (count_map + 1e-6)


# --- 3. 后处理与 RLE ---

def enhanced_post_process(prob):
    """ 边缘增强 + 连通域过滤 """
    # Sobel 算子增强篡改边界
    gx = cv2.Sobel(prob, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(prob, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    grad = grad / (grad.max() + 1e-6)

    # 融合概率图与梯度图
    enhanced = (1 - CONFIG.ALPHA_GRAD) * prob + CONFIG.ALPHA_GRAD * grad
    enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)

    mask = (enhanced > CONFIG.MIN_MEAN_CONF).astype(np.uint8)
    # 7x7 闭运算连接断裂区域
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    final_mask = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= CONFIG.MIN_PIXEL_SIZE:
            # 仅保留均值置信度达标的区域
            if enhanced[labels == i].mean() > CONFIG.MIN_MEAN_CONF:
                final_mask[labels == i] = 1

    return binary_fill_holes(final_mask).astype(np.uint8)


def mask_to_rle(mask):
    """ 转换 RLE 格式 (Kaggle 风格) """
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    if len(runs) == 0: return ""
    return json.dumps([int(x) for x in runs])


# --- 4. 主循环 ---

def main():
    model = DinoSegmenter(CONFIG.DINO_PATH, CONFIG.IMG_SIZE).to(CONFIG.DEVICE)
    if os.path.exists(CONFIG.MODEL_WEIGHTS):
        model.load_state_dict(torch.load(CONFIG.MODEL_WEIGHTS, map_location=CONFIG.DEVICE))
        print("✅ Weights Loaded.")
    model.eval()

    test_files = sorted([f for f in os.listdir(CONFIG.TEST_DIR) if f.endswith(('.jpg', '.png'))])
    results = []

    for fname in tqdm(test_files):
        try:
            pil_img = Image.open(os.path.join(CONFIG.TEST_DIR, fname)).convert("RGB")
            w, h = pil_img.size

            # 1. 自动缩放策略
            scale = 1.0
            if max(w, h) > CONFIG.MAX_PROC_SIZE:
                scale = CONFIG.MAX_PROC_SIZE / max(w, h)
                pil_img = pil_img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

            # 2. 推理融合 (全局 + 局部)
            # 全局低分辨率图
            img_global = pil_img.resize((CONFIG.IMG_SIZE, CONFIG.IMG_SIZE), Image.LANCZOS)
            prob_global = predict_batch_tta([np.array(img_global)], model)[0]
            prob_global = cv2.resize(prob_global, pil_img.size)

            # 局部高分辨率切片
            prob_detail = sliding_window_inference(pil_img, model)

            # 加权融合
            final_prob = 0.4 * prob_global + 0.6 * prob_detail

            # 3. 后处理
            mask = enhanced_post_process(final_prob)

            # 还原尺寸
            if scale != 1.0:
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

            is_forged = 1 if mask.sum() > 0 else 0
            rle_str = mask_to_rle(mask) if is_forged else ""

            results.append({"image_name": fname, "label": is_forged, "location": rle_str})

        except Exception as e:
            print(f"Error processing {fname}: {e}")
            results.append({"image_name": fname, "label": 0, "location": ""})

    pd.DataFrame(results).to_csv(CONFIG.SAVE_CSV_NAME, index=False)
    print(f"🏁 Done! Saved to {CONFIG.SAVE_CSV_NAME}")


if __name__ == "__main__":
    main()