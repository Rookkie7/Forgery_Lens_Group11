import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import AutoImageProcessor, AutoModel


class DinoTinyDecoder(nn.Module):
    def __init__(self, in_ch=1024, out_ch=1):
        super().__init__()
        # 针对 1024 通道加宽网络
        self.block1 = nn.Sequential(
            nn.Conv2d(in_ch, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.conv_out = nn.Conv2d(128, out_ch, kernel_size=1)

    def forward(self, f, target_size):
        # f: [B, 1024, 37, 37] -> 对应 518/14
        x = F.interpolate(self.block1(f), scale_factor=2, mode='bilinear', align_corners=False)  # 74x74
        x = F.interpolate(self.block2(x), scale_factor=2, mode='bilinear', align_corners=False)  # 148x148
        x = F.interpolate(self.block3(x), scale_factor=2, mode='bilinear', align_corners=False)  # 296x296
        x = self.conv_out(x)
        # 强制缩放到最终要求的 518x518
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)


class DinoSegmenter(nn.Module):
    def __init__(self, dino_path, img_size=518):
        super().__init__()
        self.img_size = img_size
        save_dir = "/root/autodl-tmp/hf_models"

        # 强制设置 processor 的 size 为 518
        self.processor = AutoImageProcessor.from_pretrained(
            dino_path,
            cache_dir=save_dir,
            size={"height": img_size, "width": img_size}
        )
        self.encoder = AutoModel.from_pretrained(dino_path, cache_dir=save_dir)

        for p in self.encoder.parameters():
            p.requires_grad = False

        self.seg_head = DinoTinyDecoder(in_ch=1024, out_ch=1)

    def forward_seg(self, x):
        # x 是来自 Dataset 的 Tensor [B, 3, 518, 518]
        # 转换为 processor 要求的格式
        imgs = (x * 255).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()

        # 强制 processor 不要做额外的缩放，只做归一化
        inputs = self.processor(images=list(imgs), return_tensors="pt").to(x.device)

        outputs = self.encoder(**inputs)
        feats = outputs.last_hidden_state  # [B, 1370, 1024] (1370 = 37*37 + 1)

        B, N, C = feats.shape
        fmap = feats[:, 1:, :].permute(0, 2, 1)  # [B, 1024, 1369]
        s = int(math.sqrt(N - 1))  # 应该是 37
        fmap = fmap.reshape(B, C, s, s)  # [B, 1024, 37, 37]

        return self.seg_head(fmap, (self.img_size, self.img_size))