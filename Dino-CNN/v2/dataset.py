import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import albumentations as A


class ForgerySegDataset(Dataset):
    def __init__(self, auth_paths, forg_paths, mask_dir, img_size=518, is_train=False):
        self.samples = []
        self.img_size = img_size
        self.is_train = is_train

        for p in forg_paths:
            stem = Path(p).stem
            m_path = os.path.join(mask_dir, f"{stem}.png")
            if os.path.exists(m_path): self.samples.append((p, m_path))

        for p in auth_paths:
            self.samples.append((p, None))

        if self.is_train:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=0.5),
                A.OneOf([
                    A.GaussNoise(p=1),
                    A.ISONoise(p=1),
                ], p=0.4),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 无论原图多大，先强制 Resize
        img = cv2.resize(img, (518, 518))

        if mask_path:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (518, 518), interpolation=cv2.INTER_NEAREST)
            mask = (mask > 0).astype(np.uint8)
        else:
            mask = np.zeros((518, 518), dtype=np.uint8)

        # 训练集增强 (此时 img 和 mask 已经是 518)
        if self.is_train:
            augmented = self.transform(image=img, mask=mask)
            img, mask = augmented['image'], augmented['mask']

        img_t = torch.from_numpy(img.astype(np.float32) / 255.).permute(2, 0, 1)
        mask_t = torch.from_numpy(mask[None, ...].astype(np.float32))
        return img_t, mask_t