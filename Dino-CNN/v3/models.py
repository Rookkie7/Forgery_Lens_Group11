import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import AutoImageProcessor, AutoModel


class FeatureFusionBlock(nn.Module):
    """用于融合不同层级特征的小模块"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip=None):
        if skip is not None:
            # 如果有跳跃连接，先拼接再卷积
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class DinoFPNDecoder(nn.Module):
    def __init__(self, embed_dim=1024, out_ch=1):
        super().__init__()
        # 每一层融合后的通道数控制
        self.layer4 = FeatureFusionBlock(embed_dim, 512)  # 处理24层
        self.layer3 = FeatureFusionBlock(512 + embed_dim, 256)  # 融合18层
        self.layer2 = FeatureFusionBlock(256 + embed_dim, 128)  # 融合12层
        self.layer1 = FeatureFusionBlock(128 + embed_dim, 64)  # 融合6层

        self.conv_out = nn.Conv2d(64, out_ch, kernel_size=1)

    def forward(self, features, target_size):
        # features 是一个列表: [f6, f12, f18, f24]
        f6, f12, f18, f24 = features

        # 自顶向下融合
        x = self.layer4(f24)  # [B, 512, 37, 37]
        x = self.layer3(x, f18)  # [B, 256, 37, 37]
        x = self.layer2(x, f12)  # [B, 128, 37, 37]
        x = self.layer1(x, f6)  # [B, 64, 37, 37]

        # 逐级放大回原图
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)  # 74
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)  # 148
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)  # 296
        x = self.conv_out(x)

        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)


class DinoSegmenter(nn.Module):
    def __init__(self, dino_path, img_size=518):
        super().__init__()
        self.img_size = img_size
        save_dir = "/root/autodl-tmp/hf_models"
        self.processor = AutoImageProcessor.from_pretrained(dino_path, cache_dir=save_dir, size=img_size)
        self.encoder = AutoModel.from_pretrained(dino_path, cache_dir=save_dir, output_hidden_states=True)

        for p in self.encoder.parameters(): p.requires_grad = False

        # 使用新的 FPN 解码器
        self.seg_head = DinoFPNDecoder(embed_dim=1024, out_ch=1)

    def forward_seg(self, x):
        imgs = (x * 255).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        inputs = self.processor(images=list(imgs), return_tensors="pt").to(x.device)
        outputs = self.encoder(**inputs)

        # 提取关键层级
        layers = [6, 12, 18, 24]
        selected_features = []

        for idx in layers:
            feat = outputs.hidden_states[idx]
            B, N, C = feat.shape
            fmap = feat[:, 1:, :].permute(0, 2, 1)
            s = int(math.sqrt(N - 1))
            selected_features.append(fmap.reshape(B, C, s, s))

        return self.seg_head(selected_features, (self.img_size, self.img_size))