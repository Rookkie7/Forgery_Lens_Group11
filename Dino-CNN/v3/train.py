import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from pathlib import Path
from tqdm import tqdm
import random
import numpy as np
from models import DinoSegmenter  # 确保你已经替换了上一条回复中的新 models.py
from dataset import ForgerySegDataset

# --- 参数设置 ---
DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
AUTH_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/White/Image"
FORG_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Image"
MASK_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Mask"
SAVE_NAME = "model_seg_fpn_v1.pt"
IMG_SIZE, BATCH_SIZE, ACC_STEPS = 518, 2, 8  # 如果显存溢出，请调小 BATCH_SIZE
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


# --- 新增：Dice Loss 实现 ---
class CombinedLoss(nn.Module):
    def __init__(self, bce_weight=0.3, dice_weight=0.7):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        # BCE Loss
        bce_loss = self.bce(logits, targets)

        # Dice Loss
        probs = torch.sigmoid(logits)
        smooth = 1e-6
        num = 2. * (probs * targets).sum(dim=(2, 3))
        den = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + smooth
        dice_loss = 1. - (num / den).mean()

        # 按照你要求的比例加权
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def run_epoch(model, loader, opt, crit, is_train=True):
    model.train() if is_train else model.eval()
    total_loss = 0
    if is_train: opt.zero_grad()

    pbar = tqdm(loader, desc="Training" if is_train else "Validating")
    for i, (x, m) in enumerate(pbar):
        x, m = x.to(DEVICE), m.to(DEVICE)
        with torch.set_grad_enabled(is_train):
            # 新的 forward_seg 会在内部处理 4 层特征融合
            logits = model.forward_seg(x)
            loss = crit(logits, m)

            if is_train:
                (loss / ACC_STEPS).backward()
                if (i + 1) % ACC_STEPS == 0:
                    opt.step()
                    opt.zero_grad()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


def main():
    seed_everything(42)

    # 数据准备 (保持原逻辑)
    auth_imgs = [str(p) for p in Path(AUTH_DIR).rglob("*") if p.suffix.lower() in ['.jpg', '.png', '.jpeg']]
    forg_imgs = [str(p) for p in Path(FORG_DIR).rglob("*") if p.suffix.lower() in ['.jpg', '.png', '.jpeg']]
    train_auth, val_auth = train_test_split(auth_imgs, test_size=0.2, random_state=42)
    train_forg, val_forg = train_test_split(forg_imgs, test_size=0.2, random_state=42)

    # 训练集平衡
    train_auth_bal = train_auth * (len(train_forg) // len(train_auth))
    train_ds = ForgerySegDataset(train_auth_bal, train_forg, MASK_DIR, IMG_SIZE, is_train=True)
    val_ds = ForgerySegDataset(val_auth, val_forg, MASK_DIR, IMG_SIZE, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # 模型与加权损失函数
    model = DinoSegmenter(DINO_PATH, IMG_SIZE).to(DEVICE)
    crit = CombinedLoss(bce_weight=0.3, dice_weight=0.7)  # 强化 Dice 权重

    # Stage 1: 只练 FPN Decoder
    print("\n[Stage 1] Training FPN Decoder Head...")
    opt1 = optim.AdamW(model.seg_head.parameters(), lr=2e-4)  # 结构变复杂了，初始学习率可略微调高
    best_v = float('inf')

    for e in range(20):  # 第一阶段不需要太久
        train_l = run_epoch(model, train_loader, opt1, crit, True)
        val_l = run_epoch(model, val_loader, None, crit, False)
        print(f"Epoch {e + 1} | Train: {train_l:.4f} | Val: {val_l:.4f}")
        if val_l < best_v:
            best_v = val_l
            torch.save(model.state_dict(), SAVE_NAME)

    # Stage 2: 全局微调 (重点在于低学习率)
    print("\n[Stage 2] Fine-tuning with Multi-layer Skip Connections...")
    model.load_state_dict(torch.load(SAVE_NAME))

    # 解冻最后 12 层以配合多层特征提取
    for param in model.encoder.encoder.layer[-12:].parameters():
        param.requires_grad = True

    opt2 = optim.AdamW([
        {'params': model.seg_head.parameters(), 'lr': 2e-5},
        {'params': model.encoder.parameters(), 'lr': 2e-7}  # 极低学习率微调 Backbone
    ])

    for e in range(30):
        train_l = run_epoch(model, train_loader, opt2, crit, True)
        val_l = run_epoch(model, val_loader, None, crit, False)
        print(f"Epoch {e + 1} (FT) | Train: {train_l:.4f} | Val: {val_l:.4f}")
        if val_l < best_v:
            best_v = val_l
            torch.save(model.state_dict(), SAVE_NAME)
            print(f"⭐ New Best Model Saved: {val_l:.4f}")


if __name__ == "__main__":
    main()