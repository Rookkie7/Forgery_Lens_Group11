import sys
import cv2
import random
import argparse
import gradio as gr
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPImageProcessor

from model.GLaMM import GLaMMForCausalLM
from model.llava import conversation as conversation_lib
from model.llava.mm_utils import tokenizer_image_token
from model.SAM.utils.transforms import ResizeLongestSide
from tools.generate_utils import center_crop, create_feathered_mask
from tools.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from tools.markdown_utils import (markdown_default, examples, title, description, article, process_markdown, colors,
                                  draw_bbox, ImageSketcher)
import os
import json
from tqdm import tqdm


def parse_args(args):
    parser = argparse.ArgumentParser(description="FakeShield Model Batch Demo")
    parser.add_argument("--version", default="./weight/fakeshield-v1-22b/MFLM")
    parser.add_argument("--DTE-FDM-output", type=str, required=True, help="第一阶段生成的jsonl路径")
    parser.add_argument("--MFLM-output", type=str, required=True, help="Mask保存目录")
    parser.add_argument("--precision", default='bf16', type=str)
    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--model_max_length", default=1536, type=int)
    parser.add_argument("--vision-tower", default="openai/clip-vit-large-patch14-336", type=str)
    parser.add_argument("--local-rank", default=0, type=int)
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument("--conv_type", default="llava_v1", type=str, choices=["llava_v1", "llava_llama_2"])
    return parser.parse_args(args)


# --- 核心辅助函数完整保留 ---

def setup_tokenizer_and_special_tokens(args):
    tokenizer = AutoTokenizer.from_pretrained(args.version, model_max_length=args.model_max_length,
                                              padding_side="right", use_fast=False)
    tokenizer.pad_token = tokenizer.unk_token
    args.bbox_token_idx = tokenizer("<bbox>", add_special_tokens=False).input_ids[0]
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    args.bop_token_idx = tokenizer("<p>", add_special_tokens=False).input_ids[0]
    args.eop_token_idx = tokenizer("</p>", add_special_tokens=False).input_ids[0]
    return tokenizer


def initialize_model(args, tokenizer):
    model_args = {k: getattr(args, k) for k in ["seg_token_idx", "bbox_token_idx", "eop_token_idx", "bop_token_idx"]}
    model = GLaMMForCausalLM.from_pretrained(args.version, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                             **model_args)
    model.config.eos_token_id, model.config.bos_token_id, model.config.pad_token_id = tokenizer.eos_token_id, tokenizer.bos_token_id, tokenizer.pad_token_id
    return model


def prepare_model_for_inference(model, args):
    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch.bfloat16, device=args.local_rank)
    model = model.bfloat16().cuda()
    return model


def grounding_enc_processor(x: torch.Tensor) -> torch.Tensor:
    IMG_MEAN, IMG_STD, IMG_SIZE = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1), torch.Tensor(
        [58.395, 57.12, 57.375]).view(-1, 1, 1), 1024
    x = (x - IMG_MEAN) / IMG_STD
    h, w = x.shape[-2:];
    x = F.pad(x, (0, IMG_SIZE - w, 0, IMG_SIZE - h))
    return x


def region_enc_processor(orig_size, post_size, bbox_img):
    orig_h, orig_w = orig_size;
    post_h, post_w = post_size
    y_scale, x_scale = post_h / orig_h, post_w / orig_w
    bboxes_scaled = [[bbox[0] * x_scale, bbox[1] * y_scale, bbox[2] * x_scale, bbox[3] * y_scale] for bbox in bbox_img]
    tensor_list = [torch.tensor(np.array([box], dtype=np.float64) / np.array([post_w, post_h, post_w, post_h]),
                                device='cuda').half().to(torch.bfloat16) for box in bboxes_scaled]
    return [torch.stack(tensor_list, dim=1).squeeze()] if len(tensor_list) > 1 else tensor_list


def prepare_mask(input_image, image_np, pred_masks, text_output, color_history):
    save_img = None;
    curr_mask = None
    for i, pred_mask in enumerate(pred_masks):
        if pred_mask.shape[0] == 0: continue
        pred_mask = pred_mask.detach().cpu().numpy()
        mask_list = [pred_mask[i] for i in range(pred_mask.shape[0])]
        if len(mask_list) > 0:
            save_img = image_np.copy();
            colors_temp = colors.copy()
            seg_count = text_output.count("[SEG]");
            mask_list = mask_list[-seg_count:]
            for curr_mask in mask_list:
                color = random.choice(colors_temp)
                if len(colors_temp) > 0: colors_temp.remove(color)
                color_history.append(color);
                curr_mask = curr_mask > 0
                save_img[curr_mask] = (image_np * 0.5 + curr_mask[:, :, None].astype(np.uint8) * np.array(color) * 0.5)[
                    curr_mask]
    if curr_mask is None: return None, None
    seg_mask = np.zeros((curr_mask.shape[0], curr_mask.shape[1], 3), dtype=np.uint8)
    seg_mask[curr_mask] = [255, 255, 255]
    return save_img, Image.fromarray(seg_mask)


# --- 修改后的 inference 函数，接受模型实例作为参数 ---

def inference(model, tokenizer, global_enc_processor, transform, input_str, all_inputs, args):
    bbox_img = all_inputs['boxes']
    input_image = all_inputs['image']

    conv = conversation_lib.conv_templates[args.conv_type].copy()
    input_str = input_str.replace('&lt;', '<').replace('&gt;', '>')
    prompt = f"The {DEFAULT_IMAGE_TOKEN} provides an overview of the picture.\n{input_str}"
    if args.use_mm_start_end:
        prompt = prompt.replace(DEFAULT_IMAGE_TOKEN,
                                DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN)

    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], "")
    prompt = conv.get_prompt()

    image_np = cv2.cvtColor(cv2.imread(input_image), cv2.COLOR_BGR2RGB)
    orig_h, orig_w = image_np.shape[:2]

    global_enc_image = global_enc_processor.preprocess(image_np, return_tensors="pt")["pixel_values"][0].unsqueeze(
        0).cuda().bfloat16()
    image_resized = transform.apply_image(image_np)
    grounding_enc_image = grounding_enc_processor(
        torch.from_numpy(image_resized).permute(2, 0, 1).contiguous()).unsqueeze(0).cuda().bfloat16()

    bboxes = region_enc_processor((orig_h, orig_w), global_enc_image.shape[1:3], bbox_img) if len(
        bbox_img) > 0 else None
    input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).cuda()

    output_ids, pred_masks = model.evaluate(global_enc_image, grounding_enc_image, input_ids, [image_resized.shape[:2]],
                                            [image_np.shape[:2]], max_tokens_new=512, bboxes=bboxes)
    text_output = \
    tokenizer.decode(output_ids[0][output_ids[0] != IMAGE_TOKEN_INDEX], skip_special_tokens=False).split("ASSISTANT: ")[
        -1].replace("\n", "").replace("  ", " ")

    color_history = [];
    save_img, seg_mask = (None, None)
    if "[SEG]" in text_output:
        save_img, seg_mask = prepare_mask(input_image, image_np, pred_masks, text_output, color_history)

    return seg_mask, text_output


# --- 重新编写的主循环逻辑 ---

if __name__ == "__main__":
    args = parse_args(sys.argv[1:])

    # 1. 加载模型（循环外，只加载一次）
    print("======== MFLM Batch Loading ========")
    tokenizer = setup_tokenizer_and_special_tokens(args)
    model = initialize_model(args, tokenizer)
    model = prepare_model_for_inference(model, args)
    global_enc_processor = CLIPImageProcessor.from_pretrained(model.config.vision_tower)
    transform = ResizeLongestSide(args.image_size)
    model.eval()

    if not os.path.exists(args.MFLM_output):
        os.makedirs(args.MFLM_output)

    # 2. 读取第一阶段生成的 JSONL
    results = []
    with open(args.DTE_FDM_output, "r", encoding="utf-8") as f:
        for line in f:
            results.append(json.loads(line))

    count_nonmask = 0
    print(f"======== Found {len(results)} items. MLFM Batch Localization Begin ========")

    for item in tqdm(results):
        input_image = item.get("image", "")
        input_text = item.get("outputs", "")

        skip_keywords = ["has not been tampered with", "not to have been tampered with", "not tampered with"]
        if any(key in input_text.lower() for key in skip_keywords):
            count_nonmask += 1
            print(f"Skipping: {input_image}, Nonmask count: {count_nonmask}")
            continue

        try:
            # 调用推理（不传入 boxes，因为是第一阶段自动生成的文本）
            seg_mask, _ = inference(model, tokenizer, global_enc_processor, transform, input_text,
                                    {'image': input_image, 'boxes': []}, args)

            if seg_mask is not None:
                filename = os.path.basename(input_image)
                # 保持原文件名存入结果目录
                save_path = os.path.join(args.MFLM_output, filename)
                seg_mask.save(save_path)
        except Exception as e:
            print(f"Error processing {input_image}: {e}")

    print(f"======== Batch Finished. Masks saved to {args.MFLM_output} ========")