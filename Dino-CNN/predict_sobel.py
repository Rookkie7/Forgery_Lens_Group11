import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import random
from v3.models import DinoSegmenter
from utils import enhanced_adaptive_mask  # 引用你定义的后处理函数

# --- 配置 (请根据你的环境修改路径) ---
DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
MODEL_WEIGHTS = "./v3/model_seg_fpn_v1.pt"
IMG_SIZE = 518
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = "./results_sobel/v3/test1"
os.makedirs(OUTPUT_DIR, exist_ok=True)


FORG_DIR = "../data/ForgeryAnalysis_Stage_1_Train/Black/Image"
MASK_DIR = "../data/ForgeryAnalysis_Stage_1_Train/Black/Mask"


def visualize_comparison(num_samples=5):
    # 1. 加载模型
    model = DinoSegmenter(DINO_PATH, IMG_SIZE).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.eval()

    random.seed(42)
    # 2. 随机挑选伪造样本
    forg_paths = random.sample(list(Path(FORG_DIR).glob("*")), min(num_samples, 20))

    for img_path in forg_paths:
        base_name = img_path.stem

        # --- 推理阶段 ---
        img_orig = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
        h, w = img_orig.shape[:2]

        # 缩放并转换为张量
        img_input = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        img_tensor = torch.from_numpy(img_input.astype(np.float32) / 255.).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model.forward_seg(img_tensor)
            prob = torch.sigmoid(logits).squeeze().cpu().numpy()

        # --- 后处理阶段 (你的核心逻辑) ---
        # 调用 utils.py 中的增强掩码函数
        mask_post, thr = enhanced_adaptive_mask(prob, alpha_grad=0.1,std_coef=1.0)

        # 将结果缩放回原图大小
        prob_resized = cv2.resize(prob, (w, h))
        mask_post_resized = cv2.resize(mask_post, (w, h), interpolation=cv2.INTER_NEAREST)

        # 3. 读取真实 GT
        gt_path = os.path.join(MASK_DIR, f"{base_name}.png")
        gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(gt_path) else np.zeros((h, w))

        # --- 绘图展示 ---
        plt.figure(figsize=(20, 5))

        # 第一列：原图
        plt.subplot(1, 4, 1)
        plt.imshow(img_rgb)
        plt.title(f"Original: {base_name}")
        plt.axis("off")

        # 第二列：原始热力图 (未处理)
        plt.subplot(1, 4, 2)
        plt.imshow(img_rgb)
        plt.imshow(prob_resized, cmap='jet', alpha=0.5)
        plt.title(f"Raw Prob (Max: {prob.max():.4f})")
        plt.axis("off")

        # 第三列：后处理后的 Mask
        plt.subplot(1, 4, 3)
        plt.imshow(mask_post_resized, cmap='gray')
        plt.title(f"Enhanced Mask (Thr: {thr:.3f})")
        plt.axis("off")

        # 第四列：Ground Truth
        plt.subplot(1, 4, 4)
        plt.imshow(gt_mask, cmap='gray')
        plt.title("Ground Truth")
        plt.axis("off")

        plt.show()

        save_name = f"{OUTPUT_DIR}/Forgery_{base_name}.png"
        plt.savefig(save_name, bbox_inches='tight')
        plt.close()

    print(f"✅ 保存至 {OUTPUT_DIR}")

if __name__ == "__main__":
    visualize_comparison(num_samples=5)