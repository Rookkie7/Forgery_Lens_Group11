import os, torch, cv2, random, itertools
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import f1_score
from v3.models import DinoSegmenter
from utils import seed_everything

# --- 配置 ---
DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"  # ！！！确保路径正确
MODEL_WEIGHTS = "./v3/model_seg_fpn_v1.pt"
FORG_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Image"
MASK_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Mask"
SAVE_DIR = "./f1_search_plots"
os.makedirs(SAVE_DIR, exist_ok=True)

IMG_SIZE = 518
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    seed_everything(42)

    # 1. 加载模型
    model = DinoSegmenter(DINO_PATH, IMG_SIZE).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.eval()

    # 2. 挑选测试样本 (由于只算像素F1，仅针对篡改图)
    all_files = sorted(list(Path(FORG_DIR).glob("*.png")))
    # 加大采样量到 30 张，让 F1 更具代表性
    sample_files = random.sample(all_files, min(len(all_files), 30))

    # 3. 预缓存概率图和GT
    cache_probs, cache_gts = [], []
    print("⏳ 正在预缓存推理结果...")
    for p in tqdm(sample_files):
        img = cv2.imread(str(p))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_t = torch.from_numpy(cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.).permute(2, 0,
                                                                                                              1).unsqueeze(
            0).to(DEVICE)

        with torch.no_grad():
            prob = torch.sigmoid(model.forward_seg(img_t)).squeeze().cpu().numpy()

        gt = cv2.imread(str(Path(MASK_DIR) / f"{p.stem}.png"), 0)
        gt = (cv2.resize(gt, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)

        cache_probs.append(prob)
        cache_gts.append(gt)

    # 4. 加大搜索力度
    # alpha_grad: 边缘比重 (0=不使用边缘，0.5=强边缘)
    # std_coef: 收缩力度 (0=大面积，3.0=极度收缩)
    alphas =  np.arange(0.0, 2.0, 0.1)
    stds = np.arange(0.3, 3.1, 0.3)  # 0.3, 0.6, ..., 3.0

    best_f1 = -1
    best_cfg = {}

    print(f"🔍 正在进行网格搜索 ({len(alphas) * len(stds)} 组组合)...")
    for a, s in itertools.product(alphas, stds):
        current_f1s = []
        for i in range(len(cache_probs)):
            # 直接内联后处理逻辑进行搜索
            gx = cv2.Sobel(cache_probs[i], cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(cache_probs[i], cv2.CV_32F, 0, 1, ksize=3)
            grad = np.sqrt(gx ** 2 + gy ** 2)
            grad = grad / (grad.max() + 1e-6)

            enhanced = (1 - a) * cache_probs[i] + a * grad
            thr = np.mean(enhanced) + s * np.std(enhanced)
            m_pred = (enhanced > thr).astype(np.uint8)

            f1 = f1_score(cache_gts[i].flatten(), m_pred.flatten(), zero_division=0)
            current_f1s.append(f1)

        avg_f1 = np.mean(current_f1s)
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            best_cfg = {'alpha': a, 'std': s}
            print(f"⭐ New Best F1: {best_f1:.4f} (Alpha: {a}, Std: {s:.1f})")

    # 5. 使用最佳参数保存对比图
    print(f"\n✅ 搜索完成。最佳像素F1: {best_f1:.4f}. 正在保存结果图到 {SAVE_DIR}...")

    for i, p in enumerate(sample_files[:15]):  # 保存前15张对比图
        prob = cache_probs[i]
        gt = cache_gts[i]

        # 应用最佳参数
        gx = cv2.Sobel(prob, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(prob, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx ** 2 + gy ** 2)
        grad = grad / (grad.max() + 1e-6)
        enhanced = (1 - best_cfg['alpha']) * prob + best_cfg['alpha'] * grad
        thr = np.mean(enhanced) + best_cfg['std'] * np.std(enhanced)
        m_pred = (enhanced > thr).astype(np.uint8)

        # 绘图
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        img_rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        img_res = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))

        axes[0].imshow(img_res)
        axes[0].set_title(f"Image: {p.name}")

        axes[1].imshow(gt, cmap='gray')
        axes[1].set_title("Ground Truth")

        # 红色 Mask 覆盖在原图上
        axes[2].imshow(img_res)
        overlay = np.zeros((IMG_SIZE, IMG_SIZE, 4))
        overlay[m_pred == 1] = [1, 0, 0, 0.5]
        axes[2].imshow(overlay)
        axes[2].set_title(
            f"Best Mask (F1: {f1_score(gt.flatten(), m_pred.flatten(), zero_division=0):.3f})\nAlpha={best_cfg['alpha']}, Std={best_cfg['std']:.1f}")

        for ax in axes: ax.axis('off')
        plt.tight_layout()
        plt.savefig(f"{SAVE_DIR}/{p.stem}_compare.png")
        plt.close()

    print(f"🎉 所有结果已保存至 {SAVE_DIR} 目录。")


if __name__ == "__main__":
    main()