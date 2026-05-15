import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from pathlib import Path
from tqdm import tqdm
import random
import numpy as np
from models import DinoSegmenter
from dataset import ForgerySegDataset

# --- 参数设置 ---
DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
AUTH_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/White/Image"
FORG_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Image"
MASK_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Train/Black/Mask"
SAVE_NAME = "model_seg_v2.pt"
IMG_SIZE, BATCH_SIZE, ACC_STEPS = 518, 2, 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 复合 Loss 定义 ---
class CombinedLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight

    def forward(self, logits, target):
        bce_loss = self.bce(logits, target)

        # Dice Loss 计算
        probs = torch.sigmoid(logits)
        intersection = (probs * target).sum()
        union = probs.sum() + target.sum()
        dice_loss = 1 - (2. * intersection + 1e-7) / (union + 1e-7)

        return self.bce_weight * bce_loss + (1 - self.bce_weight) * dice_loss


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def run_epoch(model, loader, opt, crit, is_train=True, scheduler=None):
    model.train() if is_train else model.eval()
    total_loss = 0
    if is_train: opt.zero_grad()

    pbar = tqdm(loader, desc="Training" if is_train else "Validating")
    for i, (x, m) in enumerate(pbar):
        x, m = x.to(DEVICE), m.to(DEVICE)
        with torch.set_grad_enabled(is_train):
            logits = model.forward_seg(x)
            loss = crit(logits, m)
            if is_train:
                (loss / ACC_STEPS).backward()
                if (i + 1) % ACC_STEPS == 0:
                    # 梯度裁剪，保持训练稳定
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


def main():
    seed_everything(42)
    auth_imgs = sorted([str(p) for p in Path(AUTH_DIR).glob("*") if p.suffix.lower() in ['.jpg', '.png', '.jpeg']])
    forg_imgs = sorted([str(p) for p in Path(FORG_DIR).glob("*") if p.suffix.lower() in ['.jpg', '.png', '.jpeg']])

    train_auth, val_auth = train_test_split(auth_imgs, test_size=0.2, random_state=42)
    train_forg, val_forg = train_test_split(forg_imgs, test_size=0.2, random_state=42)

    # 平衡数据集
    train_auth_bal = train_auth * (len(train_forg) // len(train_auth))
    train_ds = ForgerySegDataset(train_auth_bal, train_forg, MASK_DIR, IMG_SIZE, is_train=True)
    val_ds = ForgerySegDataset(val_auth, val_forg, MASK_DIR, IMG_SIZE, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = DinoSegmenter(DINO_PATH, IMG_SIZE).to(DEVICE)
    # 使用 0.4 BCE + 0.6 Dice，加强对形状重合度的考核
    crit = CombinedLoss(bce_weight=0.4)

    # Stage 1: 只训练解码器 (20 轮)
    print("\n[Stage 1] Training Decoder Head (Freezed Backbone)...")
    opt1 = optim.AdamW(model.seg_head.parameters(), lr=1e-4, weight_decay=1e-4)
    best_v = float('inf')

    for e in range(30):
        train_loss = run_epoch(model, train_loader, opt1, crit, True)
        val_loss = run_epoch(model, val_loader, None, crit, False)
        print(f"Epoch {e + 1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        if val_loss < best_v:
            best_v = val_loss
            torch.save(model.state_dict(), SAVE_NAME)
            print("⭐ Best Head Model Saved")

    # Stage 2: 深度微调 (解冻后12层)
    print("\n[Stage 2] Fine-tuning Backbone & Head...")
    model.load_state_dict(torch.load(SAVE_NAME))
    for param in model.encoder.encoder.layer[-12:].parameters():
        param.requires_grad = True

    # 分层学习率：Backbone 需要更小的 LR
    opt2 = optim.AdamW([
        {'params': model.seg_head.parameters(), 'lr': 2e-5},
        {'params': model.encoder.parameters(), 'lr': 2e-6}
    ], weight_decay=1e-4)

    # 余弦退火学习率
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=20, eta_min=1e-7)

    for e in range(30):
        train_loss = run_epoch(model, train_loader, opt2, crit, True)
        val_loss = run_epoch(model, val_loader, None, crit, False)
        scheduler.step()

        print(f"Epoch {e + 1} | Val Loss: {val_loss:.4f} | LR: {opt2.param_groups[1]['lr']:.8f}")
        if val_loss < best_v:
            best_v = val_loss
            torch.save(model.state_dict(), SAVE_NAME)
            print("⭐ Best Full Model Saved")


if __name__ == "__main__":
    main()