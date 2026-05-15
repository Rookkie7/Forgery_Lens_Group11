import os
import torch
import cv2
import random
import numpy as np
from tqdm import tqdm
from pathlib import Path
from PIL import Image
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
    WINDOW_SIZE = 518
    STRIDE = 300

    # 调整后的关键参数
    MIN_MEAN_CONF = 0.50  # 阈值调高，减少白边噪音
    ALPHA_GRAD = 0.40  # 稍微降低梯度权重，避免线状伪影影响
    MIN_PIXEL_SIZE = 300  # 稍微增大面积过滤阈值
    INNER_MARGIN = 16  # 窗口写入时的安全边距（去除白边的核心）
    DEBUG_SAVE_DIR = "debug_v2_results"


@torch.no_grad()
def predict_batch_tta(images_list, model):
    batch_np = np.stack(images_list)
    x = torch.from_numpy(batch_np).float().permute(0, 3, 1, 2).to(CONFIG.DEVICE) / 255.0

    # 4-Way TTA
    p1 = torch.sigmoid(model.forward_seg(x))
    p2 = torch.flip(torch.sigmoid(model.forward_seg(torch.flip(x, [3]))), [3])
    p3 = torch.flip(torch.sigmoid(model.forward_seg(torch.flip(x, [2]))), [2])
    p4 = torch.flip(torch.sigmoid(model.forward_seg(torch.flip(x, [2, 3]))), [2, 3])

    return ((p1 + p2 + p3 + p4) / 4.0).cpu().numpy()[:, 0, :, :]


def sliding_window_inference(pil_img, model):
    w_orig, h_orig = pil_img.size
    img_np = np.array(pil_img)
    full_prob = np.zeros((h_orig, w_orig), dtype=np.float32)
    count_map = np.zeros((h_orig, w_orig), dtype=np.float32)

    m = CONFIG.INNER_MARGIN
    crops, coords = [], []
    for y in range(0, h_orig, CONFIG.STRIDE):
        for x in range(0, w_orig, CONFIG.STRIDE):
            y_s = max(0, min(y, h_orig - CONFIG.WINDOW_SIZE))
            x_s = max(0, min(x, w_orig - CONFIG.WINDOW_SIZE))
            crop = img_np[y_s:y_s + CONFIG.WINDOW_SIZE, x_s:x_s + CONFIG.WINDOW_SIZE]
            if crop.shape[:2] != (CONFIG.WINDOW_SIZE, CONFIG.WINDOW_SIZE):
                crop = cv2.copyMakeBorder(crop, 0, CONFIG.WINDOW_SIZE - crop.shape[0], 0,
                                          CONFIG.WINDOW_SIZE - crop.shape[1], cv2.BORDER_REFLECT)
            crops.append(crop)
            coords.append((y_s, x_s))

            if len(crops) >= 4:
                preds = predict_batch_tta(crops, model)
                for p, (cy, cx) in zip(preds, coords):
                    # 【去白边逻辑】：只将切片的中心部分写回，抹除边缘干扰
                    h_v = min(CONFIG.WINDOW_SIZE, h_orig - cy)
                    w_v = min(CONFIG.WINDOW_SIZE, w_orig - cx)
                    # 确定安全写入范围
                    h_start, h_end = m, h_v - m
                    w_start, w_end = m, w_v - m
                    if h_end > h_start and w_end > w_start:
                        full_prob[cy + h_start:cy + h_end, cx + w_start:cx + w_end] += p[h_start:h_end, w_start:w_end]
                        count_map[cy + h_start:cy + h_end, cx + w_start:cx + w_end] += 1
                crops, coords = [], []
    return full_prob / (count_map + 1e-8)


def enhanced_post_process(prob):
    # 强制抹除最外圈 5 像素（防止融合时的残余干扰）
    prob[:5, :] = 0;
    prob[-5:, :] = 0;
    prob[:, :5] = 0;
    prob[:, -5:] = 0

    gx, gy = cv2.Sobel(prob, cv2.CV_32F, 1, 0), cv2.Sobel(prob, cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    grad = grad / (grad.max() + 1e-8)
    enhanced = (1 - CONFIG.ALPHA_GRAD) * prob + CONFIG.ALPHA_GRAD * grad

    mask = (enhanced > CONFIG.MIN_MEAN_CONF).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    final_mask = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= CONFIG.MIN_PIXEL_SIZE:
            if enhanced[labels == i].mean() > CONFIG.MIN_MEAN_CONF:
                final_mask[labels == i] = 1
    return binary_fill_holes(final_mask).astype(np.uint8)


def run_eval():
    os.makedirs(CONFIG.DEBUG_SAVE_DIR, exist_ok=True)
    model = DinoSegmenter(CONFIG.DINO_PATH, CONFIG.IMG_SIZE).to(CONFIG.DEVICE)
    model.load_state_dict(torch.load(CONFIG.MODEL_WEIGHTS, map_location=CONFIG.DEVICE))
    model.eval()

    all_forg = list(Path(CONFIG.FORG_DIR).glob("*.png")) + list(Path(CONFIG.FORG_DIR).glob("*.jpg"))
    all_auth = list(Path(CONFIG.AUTH_DIR).glob("*.png")) + list(Path(CONFIG.AUTH_DIR).glob("*.jpg"))
    samples = [(p, 1) for p in random.sample(all_forg, 50)] + [(p, 0) for p in random.sample(all_auth, 50)]
    random.shuffle(samples)

    saved_count = 0
    for img_path, label_gt in tqdm(samples):
        pil_img = Image.open(img_path).convert("RGB")
        w, h = pil_img.size

        # 推理
        prob_detail = sliding_window_inference(pil_img, model)
        img_small = pil_img.resize((CONFIG.IMG_SIZE, CONFIG.IMG_SIZE), Image.LANCZOS)
        prob_global = cv2.resize(predict_batch_tta([np.array(img_small)], model)[0], (w, h))
        final_prob = 0.4 * prob_global + 0.6 * prob_detail

        # 后处理
        mask = enhanced_post_process(final_prob)

        # 4. 可视化保存 (原图 | 热力图 | Mask)
        if label_gt == 1 and saved_count < 10:
            orig_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            # 生成热力图
            heatmap = cv2.applyColorMap((final_prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
            # 生成 Mask 可视化
            mask_vis = cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

            # 横向拼接
            combined_vis = np.hstack([orig_cv, heatmap, mask_vis])
            # 缩放以便于查看
            target_h = 600
            target_w = int((3 * w) * (target_h / h))
            combined_vis = cv2.resize(combined_vis, (target_w, target_h))

            cv2.imwrite(f"{CONFIG.DEBUG_SAVE_DIR}/{img_path.stem}_all.png", combined_vis)
            saved_count += 1

    print(f"🏁 可视化完成，请在 {CONFIG.DEBUG_SAVE_DIR} 查看结果。")


if __name__ == "__main__":
    run_eval()