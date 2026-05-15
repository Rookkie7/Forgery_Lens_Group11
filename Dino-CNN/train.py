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
DINO_PATH = "facebook/dinov2-large"
AUTH_DIR = "../data/ForgeryAnalysis_Stage_1_Train/White/Image"
FORG_DIR = "../data/ForgeryAnalysis_Stage_1_Train/Black/Image"
MASK_DIR = "../data/ForgeryAnalysis_Stage_1_Train/Black/Mask"
SAVE_NAME = "model_seg_final.pt"
IMG_SIZE, BATCH_SIZE, ACC_STEPS = 518, 2, 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def run_epoch(model, loader, opt, crit, is_train=True):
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
                    opt.step()
                    opt.zero_grad()
        total_loss += loss.item()
    return total_loss / len(loader)


def main():
    seed_everything(42)
    auth_imgs = [str(p) for p in Path(AUTH_DIR).rglob("*") if p.suffix.lower() in ['.jpg', '.png', '.jpeg']]
    forg_imgs = [str(p) for p in Path(FORG_DIR).rglob("*") if p.suffix.lower() in ['.jpg', '.png', '.jpeg']]

    train_auth, val_auth = train_test_split(auth_imgs, test_size=0.2, random_state=42)
    train_forg, val_forg = train_test_split(forg_imgs, test_size=0.2, random_state=42)

    # 过采样平衡真假比例 (1:1)
    train_auth_bal = train_auth * (len(train_forg) // len(train_auth))
    val_auth_bal = val_auth * (len(val_forg) // len(val_auth))

    train_ds = ForgerySegDataset(train_auth_bal, train_forg, MASK_DIR, IMG_SIZE, is_train=True)
    val_ds = ForgerySegDataset(val_auth_bal, val_forg, MASK_DIR, IMG_SIZE, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = DinoSegmenter(DINO_PATH, IMG_SIZE).to(DEVICE)
    crit = nn.BCEWithLogitsLoss()

    # Stage 1: Head Only
    print("\n[Stage 1] Training Decoder Head...")
    opt1 = optim.AdamW(model.seg_head.parameters(), lr=1e-4)
    best_v = float('inf')
    for e in range(15):
        run_epoch(model, train_loader, opt1, crit, True)
        v_loss = run_epoch(model, val_loader, None, crit, False)
        print(f"E{e + 1} Val Loss: {v_loss:.4f}")
        if v_loss < best_v:
            best_v = v_loss
            torch.save(model.state_dict(), SAVE_NAME)

    # Stage 2: Fine-tuning
    print("\n[Stage 2] Fine-tuning Backbone...")
    model.load_state_dict(torch.load(SAVE_NAME))
    for param in model.encoder.encoder.layer[-12:].parameters(): param.requires_grad = True
    opt2 = optim.AdamW([{'params': model.seg_head.parameters(), 'lr': 1e-5},
                        {'params': model.encoder.parameters(), 'lr': 5e-7}])
    for e in range(15):
        run_epoch(model, train_loader, opt2, crit, True)
        v_loss = run_epoch(model, val_loader, None, crit, False)
        print(f"E{e + 1} Val Loss: {v_loss:.4f}")
        if v_loss < best_v:
            best_v = v_loss
            torch.save(model.state_dict(), SAVE_NAME)


if __name__ == "__main__": main()