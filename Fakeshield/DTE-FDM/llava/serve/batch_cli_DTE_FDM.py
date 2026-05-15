import argparse
import torch
import os
import glob
import json
from tqdm import tqdm
from PIL import Image
from transformers import TextStreamer

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path

import torchvision.models as models
import torch.nn as nn
from torchvision import transforms


# --- 第一阶段 DomainTagGenerator 保持不变 ---
class DomainTagGenerator:
    def __init__(self, model_path, num_classes=3, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = models.resnet50(pretrained=False)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def predict(self, image):
        image = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(image)
            _, predicted = torch.max(outputs, 1)
        return predicted.item()


# --- 新增：单次推理核心函数 ---
def run_inference(image_path, tokenizer, model, image_processor, context_len, dtg_model, args):
    # 1. 判断篡改类型 (DTG)
    image = Image.open(image_path).convert('RGB')
    # label = dtg_model.predict(image)

    # 2. 构建 Prompt (根据你的需求，这里保留英文以确保第二阶段 Mask 准确)
    # 如果你想强行中文，请参考之前的建议修改这里
    inp = "Was this photo taken directly from the camera without any processing? Has it been tampered with by any artificial photo modification techniques such as ps? Please zoom in on any details in the image, paying special attention to the edges of the objects, capturing some unnatural edges and perspective relationships, some incorrect semantics, unnatural lighting and darkness etc."

    # if label == 0:
    #     inp = "This is a picture that is suspected to have been tampered with by AIGC inpainting. " + inp
    # elif label == 1:
    #     inp = "This is a picture that is suspected to have been tampered with by DeepFake. " + inp
    # elif label == 2:
    #     inp = "This is a picture that is suspected to have been tampered with by Photoshop. " + inp
    inp = "This is a picture that is suspected to have been tampered with by AIGC inpainting. " + inp



    # labels= ["AIGC",'DeepFake',"Photoshop"]
    # print(f"DTG判断的类别是{labels[label]}")

    # 3. 对话模板处理
    conv = conv_templates[args.conv_mode].copy()
    if model.config.mm_use_im_start_end:
        query = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + inp
    else:
        query = DEFAULT_IMAGE_TOKEN + '\n' + inp

    conv.append_message(conv.roles[0], query)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    # 4. 图像处理
    image_tensor = process_images([image], image_processor, model.config).to(model.device, dtype=torch.float16)
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(
        model.device)

    # 5. 生成结果
    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            do_sample=True if args.temperature > 0 else False,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            use_cache=True)

        # output_ids = model.generate(
        #     input_ids,
        #     images=image_tensor,
        #     do_sample=False,
        #     num_beams=1,
        #     temperature=0,
        #     max_new_tokens=args.max_new_tokens,
        #     use_cache=True)

    outputs = tokenizer.decode(output_ids[0]).strip()
    # 清理多余 Token
    if outputs.endswith(stop_str):
        outputs = outputs[:-len(stop_str)]
    outputs = outputs.replace("<s>", "").replace("</s>", "").strip()

    return outputs


def main(args):
    disable_torch_init()

    # 1. 加载所有模型 (只加载一次)
    print("======== Loading Models ========")
    model_name = "llava-v1.5-13b"
    tokenizer, model, image_processor, context_len = load_pretrained_model(args.model_path, args.model_base, model_name,
                                                                           device=args.device)
    print(f"DEBUG: image_processor is {image_processor}")  # 看看这里输出是不是 None
    dtg_model = DomainTagGenerator(args.DTG_path, device=args.device)

    # 自动推断 conv_mode
    if args.conv_mode is None:
        if "llama-2" in model_name.lower():
            args.conv_mode = "llava_llama_2"
        elif "v1" in model_name.lower():
            args.conv_mode = "llava_v1"
        else:
            args.conv_mode = "llava_v0"

    # 2. 获取图片列表
    if os.path.isdir(args.image_path):
        image_files = glob.glob(os.path.join(args.image_path, "*.[jJ][pP][gG]")) + \
                      glob.glob(os.path.join(args.image_path, "*.[pP][nN][gG]"))
        image_files = sorted(image_files)
    else:
        image_files = [args.image_path]

    print(f"Found {len(image_files)} images to process.")

    # 3. 循环推理并直接写入 JSONL
    with open(args.output_path, "w", encoding="utf-8") as f:
        for img_path in tqdm(image_files, desc="Batch Inference"):
            try:
                result_text = run_inference(img_path, tokenizer, model, image_processor, context_len, dtg_model, args)

                # 构造并保存单行结果
                entry = {"image": os.path.abspath(img_path), "outputs": result_text}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush()  # 实时刷新到硬盘，防止程序崩溃丢失数据
            except Exception as e:
                print(f"\nError processing {img_path}: {e}")

    print(f"\n======== Batch Inference Finished. Results saved to {args.output_path} ========")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--DTG-path", type=str, required=True)
    parser.add_argument("--image-path", type=str, required=True, help="Path to image file or directory")
    parser.add_argument("--output-path", type=str, required=True, help="Path to save output .jsonl file")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--conv-mode", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    main(args)