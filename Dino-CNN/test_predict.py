import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from models import DinoSegmenter
from pathlib import Path
import random

# --- 配置 ---
DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
MODEL_WEIGHTS = "model_seg_final.pt"
IMG_SIZE = 518
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = "./results_with_mask"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 数据路径
AUTH_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/White/Image"
FORG_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Image"
MASK_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Mask"  # 只有篡改图有掩码


def load_model():
    model = DinoSegmenter(DINO_PATH, IMG_SIZE).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.eval()
    return model


def batch_predict(model, img_list, label_type):
    for i, img_path in enumerate(img_list):
        base_name = Path(img_path).stem

        # 1. 读取原图
        img_orig = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
        h, w = img_orig.shape[:2]

        # 2. 模型推理
        img_input = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        img_tensor = torch.from_numpy(img_input.astype(np.float32) / 255.).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model.forward_seg(img_tensor)
            prob = torch.sigmoid(logits).squeeze().cpu().numpy()
        prob_resized = cv2.resize(prob, (w, h))

        # 3. 读取真实 Mask (仅针对 Forged 组)
        gt_mask = None
        if label_type == "Forged":
            # 假设 Mask 文件名与图片名一致，且为 .png
            mask_path = os.path.join(MASK_DIR, f"{base_name}.png")
            if os.path.exists(mask_path):
                gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            else:
                # 兼容性处理：如果找不到 .png 试下 .jpg
                mask_path_alt = os.path.join(MASK_DIR, f"{base_name}.jpg")
                if os.path.exists(mask_path_alt):
                    gt_mask = cv2.imread(mask_path_alt, cv2.IMREAD_GRAYSCALE)

        # 4. 绘图 (三列布局)
        cols = 3 if label_type == "Forged" else 2
        plt.figure(figsize=(18 if cols == 3 else 12, 6))

        # 第一列：原图
        plt.subplot(1, cols, 1)
        plt.imshow(img_rgb)
        plt.title(f"Orig: {base_name}")
        plt.axis("off")

        # 第二列：预测热力图叠层
        plt.subplot(1, cols, 2)
        plt.imshow(img_rgb)
        max_score = prob_resized.max()
        # 只要最大概率 > 0.1 就显示红色
        plt.imshow(prob_resized, cmap='Reds', alpha=0.5 if max_score > 0.1 else 0)
        plt.title(f"Pred Score: {max_score:.4f}")
        plt.axis("off")

        # 第三列：真实掩码 (针对篡改图)
        if gt_mask is not None:
            plt.subplot(1, cols, 3)
            plt.imshow(gt_mask, cmap='gray')
            plt.title("Ground Truth Mask")
            plt.axis("off")

        save_name = f"{OUTPUT_DIR}/{label_type}_{base_name}.png"
        plt.savefig(save_name, bbox_inches='tight')
        plt.close()

    print(f"✅ {label_type} 组处理完成，保存至 {OUTPUT_DIR}")


if __name__ == "__main__":
    net = load_model()

    # 随机抽样
    # 增加采样数量到 10 张，看得更全面
    auth_imgs = random.sample([str(p) for p in Path(AUTH_DIR).glob("*")], min(5, len(list(Path(AUTH_DIR).glob("*")))))
    forg_imgs = random.sample([str(p) for p in Path(FORG_DIR).glob("*")], min(5, len(list(Path(FORG_DIR).glob("*")))))

    batch_predict(net, auth_imgs, "Authentic")
    batch_predict(net, forg_imgs, "Forged")