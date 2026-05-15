import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import AutoImageProcessor, AutoModel


class DinoDecoderWithSkip(nn.Module):
    def __init__(self, in_ch=1024, out_ch=1):
        super().__init__()
        # 逐级融合与卷积
        self.block1 = nn.Sequential(
            nn.Conv2d(in_ch, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.conv_out = nn.Conv2d(128, out_ch, kernel_size=1)

    def forward(self, f, target_size):
        # f: [B, 1024, 37, 37]
        x = F.interpolate(self.block1(f), scale_factor=2, mode='bilinear', align_corners=False)  # 74x74
        x = F.interpolate(self.block2(x), scale_factor=2, mode='bilinear', align_corners=False)  # 148x148
        x = F.interpolate(self.block3(x), scale_factor=2, mode='bilinear', align_corners=False)  # 296x296
        x = self.conv_out(x)
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)


class DinoSegmenter(nn.Module):
    def __init__(self, dino_path, img_size=518):
        super().__init__()
        self.img_size = img_size
        save_dir = "/root/autodl-tmp/hf_models"

        self.processor = AutoImageProcessor.from_pretrained(
            dino_path, cache_dir=save_dir,
            size={"height": img_size, "width": img_size}
        )
        # 必须设置 output_hidden_states=True 以获取中间层特征
        self.encoder = AutoModel.from_pretrained(
            dino_path, cache_dir=save_dir, output_hidden_states=True
        )

        for p in self.encoder.parameters():
            p.requires_grad = False

        self.seg_head = DinoDecoderWithSkip(in_ch=1024, out_ch=1)

    def forward_seg(self, x):
        imgs = (x * 255).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        inputs = self.processor(images=list(imgs), return_tensors="pt").to(x.device)

        outputs = self.encoder(**inputs)
        # 取最后一层的特征图
        feats = outputs.last_hidden_state

        B, N, C = feats.shape
        fmap = feats[:, 1:, :].permute(0, 2, 1)
        s = int(math.sqrt(N - 1))
        fmap = fmap.reshape(B, C, s, s)

        return self.seg_head(fmap, (self.img_size, self.img_size))