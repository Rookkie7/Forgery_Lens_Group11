import os
import torch
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from PIL import Image
from pycocotools import mask as mask_utils
from scipy.ndimage import binary_fill_holes
from models import DinoSegmenter

# --- 1. 环境与路径配置 ---
DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
MODEL_WEIGHTS = "model_seg_fpn_v1.pt"
TEST_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Test/Image"
SAVE_CSV_NAME = "submission_tta_2scale_0.5_300.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. 核心算法参数 ---
SCALES = [518, 784]  # 多尺度：518看全局逻辑，784看AIGC细节
BEST_THR = 0.5  # 概率阈值
BEST_MIN_AREA = 300  # 连通域面积过滤（针对AIGC调大）


# --- 3. 工具函数 ---
def mask_to_rle(binary_mask: np.ndarray) -> str:
    """ 将二值 Mask 转换为比赛要求的 RLE 编码 """
    if binary_mask is None or np.sum(binary_mask) == 0:
        return ""
    mask_fortran = np.asfortranarray(binary_mask.astype(np.uint8))
    rle = mask_utils.encode(mask_fortran)
    return rle['counts'].decode('ascii')


@torch.no_grad()
def powerful_inference(pil_img, model):
    """
    执行多尺度 + 翻转 TTA 推理
    原理：利用 DINOv2 的位置编码插值特性，无需重训即可跑高分辨率
    """
    w_orig, h_orig = pil_img.size
    combined_prob = np.zeros((h_orig, w_orig), dtype=np.float32)

    for s in SCALES:
        # 1. 尺度缩放
        img_res = pil_img.resize((s, s), Image.LANCZOS)
        img_np = np.array(img_res)

        # 2. 准备 TTA Batch: [原图, 水平翻转]
        img_flip = np.flip(img_np, axis=1).copy()
        batch_x = torch.from_numpy(np.stack([img_np, img_flip])).float().permute(0, 3, 1, 2).to(DEVICE) / 255.0

        # 3. 直接调用 forward_seg (内部会自动处理 processor)
        logits = model.forward_seg(batch_x)
        probs = torch.sigmoid(logits).cpu().numpy()  # (2, 1, s, s)

        # 4. 融合 TTA 结果 (均值)
        p_s = (probs[0, 0] + np.flip(probs[1, 0], axis=1)) / 2.0

        # 5. 映射回原图尺寸并累加
        combined_prob += cv2.resize(p_s, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)

    return combined_prob / len(SCALES)


def post_process_coherent(prob):
    """ 连贯性后处理：解决 AIGC 区域识别不均的问题 """
    # 1. 轻微高斯平滑，让 Mask 边缘圆润
    prob = cv2.GaussianBlur(prob, (5, 5), 0)

    # 2. 二值化
    mask = (prob > BEST_THR).astype(np.uint8)

    # 3. 闭运算 (Closing)：连接断裂的 Mask 块，消除内部孔洞
    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 4. 连通域分析与面积过滤
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    final_mask = np.zeros_like(mask)
    is_forged = 0

    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= BEST_MIN_AREA:
            final_mask[labels == i] = 1
            is_forged = 1

    # 5. 最后的孔洞填充 (基于连通后的块)
    if is_forged:
        final_mask = binary_fill_holes(final_mask).astype(np.uint8)

    return is_forged, final_mask


# --- 4. 执行推理任务 ---
def main():
    # 初始化模型
    # 注意：虽然初始化传入 518，但 forward_seg 内部支持动态尺寸
    model = DinoSegmenter(DINO_PATH, img_size=518).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.eval()

    test_files = [f for f in os.listdir(TEST_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    results = []

    print(f"🔥 开始多尺度 TTA 推理 (Scales: {SCALES})...")
    for fname in tqdm(test_files):
        img_path = os.path.join(TEST_DIR, fname)
        try:
            pil_img = Image.open(img_path).convert("RGB")

            # 执行多维度融合推理
            prob = powerful_inference(pil_img, model)

            # 生成连贯的 Mask
            is_forged, final_mask = post_process_coherent(prob)

            # RLE 编码
            rle_str = mask_to_rle(final_mask) if is_forged else ""

            results.append({
                "image_name": fname,
                "label": is_forged,
                "location": rle_str
            })
        except Exception as e:
            print(f"Error processing {fname}: {e}")
            results.append({"image_name": fname, "label": 0, "location": ""})

    # 保存 CSV
    df = pd.DataFrame(results)
    df.to_csv(SAVE_CSV_NAME, index=False)
    print(f"✅ 任务完成！提交文件已生成: {SAVE_CSV_NAME}")


if __name__ == "__main__":
    main()