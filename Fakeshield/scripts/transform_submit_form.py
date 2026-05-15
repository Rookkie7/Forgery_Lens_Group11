import os
import cv2
import json
import pandas as pd
import numpy as np
from tqdm import tqdm

# 正确的导入方式
try:
    import pycocotools.mask as mask_util
except ImportError:
    print("错误：未找到 pycocotools。请运行 'pip install pycocotools'。")
    raise


def mask_file_to_rle(mask_path: str) -> str:
    """使用 pycocotools 将掩膜转换为标准 RLE 格式"""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return ""

    # 1. 转换为二值图像 (0 或 1)
    binary_mask = (mask > 127).astype(np.uint8)

    # 2. 必须转为 Fortran 顺序 (列优先) 的数组，pycocotools 才能正确编码
    mask_fortran = np.asfortranarray(binary_mask)

    # 3. 使用正确的模块调用接口
    rle_dict = mask_util.encode(mask_fortran)

    # pycocotools 生成的 counts 是 bytes，CSV 存储需要 decode 成字符串
    if isinstance(rle_dict['counts'], bytes):
        rle_dict['counts'] = rle_dict['counts'].decode('utf-8')

    return json.dumps(rle_dict)


def generate_submission(jsonl_path, mask_dir, output_csv):
    # --- 核心逻辑：建立 Mask 文件名索引 (不看后缀) ---
    mask_map = {}
    if os.path.exists(mask_dir):
        for filename in os.listdir(mask_dir):
            name_part, ext = os.path.splitext(filename)
            # 支持 png, jpg, jpeg
            if ext.lower() in ['.png', '.jpg', '.jpeg']:
                mask_map[name_part] = os.path.join(mask_dir, filename)

    data_list = []

    print(f"Reading results from {jsonl_path}...")
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    for line in tqdm(lines, desc="Encoding RLE"):
        item = json.loads(line)
        img_abs_path = item.get("image", "")
        explanation = item.get("outputs", "").strip()

        # 获取文件名主体，例如从 "path/to/X123.jpg" 得到 "X123"
        image_name = os.path.basename(img_abs_path)
        pure_name = os.path.splitext(image_name)[0]

        # 通过文件名主体在 mask_map 中查找，自动处理 png/jpg 后缀问题
        mask_path = mask_map.get(pure_name)

        if mask_path and os.path.exists(mask_path):
            label = 1
            location = mask_file_to_rle(mask_path)
        else:
            label = 0
            location = ""

        data_list.append({
            "image_name": image_name,
            "label": label,
            "location": location,
            "explanation": explanation
        })

    # 4. 生成并保存 CSV
    df = pd.DataFrame(data_list)
    df = df.sort_values("image_name")
    df.to_csv(output_csv, index=False, encoding='utf-8')

    print(f"\n======== 转换成功 ========")
    print(f"结果已保存: {output_csv}")
    print(f"总计: {len(df)} | 篡改(1): {sum(df['label'] == 1)} | 真实(0): {sum(df['label'] == 0)}")


if __name__ == "__main__":
    # 配置路径
    JSONL_PATH = "./result/batch_results.jsonl"
    MASK_DIR = "./result/masks_1"
    OUTPUT_CSV = "./result/submission.csv"

    generate_submission(JSONL_PATH, MASK_DIR, OUTPUT_CSV)