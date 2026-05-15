import os
import torch
import cv2
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from PIL import Image
from pycocotools import mask as mask_utils
from scipy.ndimage import binary_fill_holes
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# --- 1. 核心路径配置 (确保指向 AutoDL 数据盘) ---
DINO_PATH = "/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
QWEN_PATH = "/root/autodl-tmp/hf_models/Qwen2-VL-7B-Instruct"
MODEL_WEIGHTS = "model_seg_fpn_v1.pt"
TEST_DIR = "/root/autodl-tmp/data/ForgeryAnalysis_Stage_1_Test/Image"
SAVE_CSV_NAME = "/root/autodl-tmp/DINO_CNN/v3/results/submission_final.csv"
TEMP_MASK_DIR = "/root/autodl-tmp/DINO_CNN/v3/temp_masks"
os.makedirs(TEMP_MASK_DIR, exist_ok=True)

# 检测参数
BEST_THR = 0.6
BEST_MIN_AREA = 300
IMG_SIZE = 518

# 导入你之前的检测模型
from models import DinoSegmenter


class ForgeryExpert:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("🕒 加载 DINOv2 检测模型...")
        self.detector = DinoSegmenter(DINO_PATH, IMG_SIZE).to(self.device)
        self.detector.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=self.device))
        self.detector.eval()

        print("🕒 加载 Qwen2-VL 解释模型 (bf16模式)...")
        # 48G 显存优化：加载 bf16 精度
        self.llm = Qwen2VLForConditionalGeneration.from_pretrained(
            QWEN_PATH,
            dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True
        )
        self.processor = AutoProcessor.from_pretrained(QWEN_PATH, local_files_only=True,use_fast=True)

    @torch.no_grad()
    def detect_step(self, img_pil):
        """阶段 1: DINOv2 获取定位 Mask"""
        w, h = img_pil.size
        img_t = torch.from_numpy(np.array(img_pil.resize((IMG_SIZE, IMG_SIZE))) / 255.).float().permute(2, 0,
                                                                                                        1).unsqueeze(
            0).to(self.device)

        prob = torch.sigmoid(self.detector.forward_seg(img_t)).squeeze().cpu().numpy()
        prob_res = cv2.resize(prob, (w, h))

        mask = (prob_res > BEST_THR).astype(np.uint8)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

        final_mask = np.zeros_like(mask)
        is_forged = 0
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= BEST_MIN_AREA:
                final_mask[labels == i] = 1
                is_forged = 1

        if is_forged:
            final_mask = binary_fill_holes(final_mask).astype(np.uint8)
        return is_forged, final_mask

    def explain_step(self, img_path, is_forged, mask):
        """阶段 2: Qwen2-VL 双图输入生成专家报告"""

        # 统一使用 Path 处理路径
        img_p = Path(img_path)
        content = [{"type": "image", "image": img_path}]
        mask_tmp_path = None

        if is_forged:
            # 使用 .stem 获取不含后缀的文件名，确保 png/jpg 都能处理
            mask_name = f"{img_p.stem}_mask_tmp.png"
            mask_tmp_path = os.path.join(TEMP_MASK_DIR, mask_name)

            # 保存二值化 Mask
            Image.fromarray(mask * 255).convert("RGB").save(mask_tmp_path)
            content.append({"type": "image", "image": mask_tmp_path})

            # Few-shot Prompt
            prompt = f"""任务：你是一位AI图片篡改鉴定专家。经过算法检测，该图像经过算法检测为篡改。
输入包含两张图：第一张是图片原图，第二张是算法检测出的异常区域掩膜（白色为可疑点）。请你根据图片，参考示例，详细分析伪造原因，并定位伪造区域，并给出该区域在视觉上表现和逻辑上不一致的原因。
参考回答示例：这是一份伪造的《Artificial Intelligence: A Modern Approach》书籍封面局部图像。图像中存在两处关键篡改区域：第一处位于坐标[134, 809, 244, 845]内容为“paris”；第二处位于坐标[130, 846, 314, 885]内容为“dozen”。篡改文字在字体风格、印刷质感和排版位置上与原始作者署名“STUART RUSSELL”存在显著差异，表现为笔画更粗、边缘模糊、缺乏学术出版物应有的清晰锐度，且基线略低于正常排版位置；篡改区域的红色封面背景异常平滑，缺失真实印刷品应有的纸张纤维或油墨微结构，文字边缘还呈现出不自然的抗锯齿效果，符合“擦除-覆盖”操作后的典型伪影特征。“paris dozen”既非作者、译者、出版社，也非任何版本标识，不符合学术出版规范，且该短语本身语义无关联性，在正式书籍封面上出现不合理。综上所述，该图像系人为伪造，其目的很可能是遮蔽原作者“Peter Norvig”的署名并植入无关文本以制造混淆，不具备真实性与可信度。
请根据掩膜定位及图像原图，参考回答示例，详细分析原图中对应位置的视觉痕迹（如背景平滑、边缘突兀）与逻辑矛盾, 针对每一处篡改，给出坐标，然后给出篡改理由"""
        else:
            mask_tmp_path = None
            prompt = f"""任务：你是一位AI图像篡改鉴定专家。该图片经算法检测为真实。请对当前图片进行审读，分析其光影一致性、字体印刷特征和逻辑完整性，证明其真实性。下面为你的参考示例：
            参考回答示例：这是一张真实拍摄的中式餐厅“晋大碗刀削面”店面招牌照片，未发现数字伪造或后期篡改的痕迹。招牌上的红色主店名、蓝色菜品名称以及“山西”地域标识在字体、颜色、立体厚度和材质光泽等方面高度一致，符合工业化制作标准，文字排布与招牌物理结构吻合，无错位或透视异常；招牌与上方斑驳墙体及右侧树木之间的边界过渡自然，边缘清晰，未见人工抠图导致的生硬轮廓或异常光晕，整幅图像的感光噪声分布均匀，全局光照包括镜头炫光、物体受光面、阴影方向及环境反射均符合右侧单一主光源的物理规律，体现出真实拍摄的光学一致性。招牌中“晋”作为山西省简称，与“山西”标志及主营“刀削面”形成明确的地域菜系关联，逻辑紧密；餐厅在主打面食基础上提供“家常菜”“盖饭”“砂锅”“水饺”等多样化菜品，符合中式餐饮门店常见的经营策略，与行业常识相符。综合分析，该图像真实记录了一个实际存在的餐饮场景。
                     """


        messages = [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]

        # 生成逻辑
        # 32768 是总限制，我们给图片分配一个合理的上限（例如 1024*1024 左右的像素）
        # 这样一张图大约占用 1000-2000 token，两张图也就 4000 左右，非常安全

        # 1. 设置最大和最小像素（直接影响 Token 数量）
        min_pixels = 256 * 28 * 28
        max_pixels = 1024 * 28 * 28  # 限制在这个范围内，既清晰又不会溢出

        # 2. 调用处理器时加入像素限制参数
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
            min_pixels=min_pixels,
            max_pixels=max_pixels
        ).to(self.device)

        generated_ids = self.llm.generate(**inputs, max_new_tokens=512)
        output_text = self.processor.batch_decode(
            generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )[0]

        # # 清理临时文件
        # if mask_tmp_path and os.path.exists(mask_tmp_path):
        #     os.remove(mask_tmp_path)

        return output_text

    def mask_to_rle(self, mask):
        if mask is None or np.sum(mask) == 0: return ""
        mask_fortran = np.asfortranarray(mask.astype(np.uint8))
        rle_dict = mask_utils.encode(mask_fortran)
        if isinstance(rle_dict['counts'], bytes):
            rle_dict['counts'] = rle_dict['counts'].decode('utf-8')
        return json.dumps(rle_dict)


# --- 2. 主执行程序 (带断点续传) ---
def main():
    expert = ForgeryExpert()
    test_files = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith(('.jpg', '.png'))])

    results = []
    # if os.path.exists(SAVE_CSV_NAME):
    #     results = pd.read_csv(SAVE_CSV_NAME).to_dict('records')
    #     done_files = {r['image_name'] for r in results}
    #     print(f"⏩ 跳过已处理的 {len(done_files)} 张图片")
    # else:
    #     done_files = set()

    print(f"🚀 开始全流程处理，共 {len(test_files)} 张...")

    for fname in tqdm(test_files):
    # for fname in tqdm(test_files[:5]):
    #     if fname in done_files: continue

        img_path = os.path.join(TEST_DIR, fname)
        try:
            pil_img = Image.open(img_path).convert("RGB")

            # 1. 检测定位
            is_forged, mask = expert.detect_step(pil_img)

            # 2. 视觉解释
            explanation = expert.explain_step(img_path, is_forged, mask)

            # 3. 结果保存
            results.append({
                "image_name": fname,
                "label": is_forged,
                "location": expert.mask_to_rle(mask) if is_forged else "",
                "explanation": explanation
            })

            # 定期磁盘写入备份
            if len(results) % 5 == 0:
                pd.DataFrame(results).to_csv(SAVE_CSV_NAME, index=False, encoding='utf-8')

        except Exception as e:
            print(f"❌ 处理 {fname} 失败: {e}")

    pd.DataFrame(results).to_csv(SAVE_CSV_NAME, index=False, encoding='utf-8')
    print(f"🏁 任务完成！结果保存在: {SAVE_CSV_NAME}")


if __name__ == "__main__":
    main()