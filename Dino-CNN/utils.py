import os
import random
import numpy as np
import torch
import cv2


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# def enhanced_adaptive_mask(prob, alpha_grad=0.35):
#     # 边缘增强后期处理
#     gx = cv2.Sobel(prob, cv2.CV_32F, 1, 0, ksize=3)
#     gy = cv2.Sobel(prob, cv2.CV_32F, 0, 1, ksize=3)
#     grad_mag = np.sqrt(gx ** 2 + gy ** 2)
#     grad_norm = grad_mag / (grad_mag.max() + 1e-6)
#
#     enhanced = (1 - alpha_grad) * prob + alpha_grad * grad_norm
#     enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)
#
#     thr = np.mean(enhanced) + 1.0 * np.std(enhanced)
#     mask = (enhanced > thr).astype(np.uint8)
#     mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
#     return mask, thr

def enhanced_adaptive_mask(prob, alpha_grad=0.1, std_coef=1.0):
    """
    针对锐度和大小优化的版本
    :param prob: 模型输出的概率图 [0, 1]
    :param alpha_grad: 边缘增强权重。调低 (0.1) 有助于保持掩码瘦身。
    :param std_coef: 阈值收缩系数。调高 (1.0+) 会让掩码变小变瘦。
    """
    # 1. 边缘增强 (Sobel)
    gx = cv2.Sobel(prob, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(prob, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    grad_norm = grad_mag / (grad_mag.max() + 1e-6)

    # 叠加边缘，但 alpha_grad 设低一点避免边缘肥大
    enhanced = (1 - alpha_grad) * prob + alpha_grad * grad_norm
    # --- 注意：去掉了 GaussianBlur 以保持边缘锐利 ---
    # 2. 动态阈值：增加 std_coef 是“瘦身”的关键
    thr = np.mean(enhanced) + std_coef * np.std(enhanced)

    # 3. 二值化
    mask = (enhanced > thr).astype(np.uint8)

    # 4. 形态学操作：核缩小到 (3,3) 避免过度膨胀
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    return mask, thr


def finalized_mask_strategy(prob, std_coef=1.2):
    """
    根据搜索结果优化的最简策略：
    1. 弃用 Sobel (alpha_grad=0)
    2. 弃用 高斯模糊 (保持锐度)
    3. 强力 Std 收缩 (std_coef=2.4)
    """
    # 直接计算均值和标准差
    mean_val = np.mean(prob)
    std_val = np.std(prob)

    # 动态阈值计算
    thr = mean_val + std_coef * std_val

    # 生成二值掩码
    mask = (prob > thr).astype(np.uint8)

    # 仅保留一个微小的形态学闭运算，用于填补预测内部极小的空隙
    # 如果边缘已经很锐利，这一步甚至也可以省去
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    return mask, thr