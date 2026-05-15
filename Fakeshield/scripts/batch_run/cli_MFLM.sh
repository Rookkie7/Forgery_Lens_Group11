WEIGHT_PATH=./weight/fakeshield-v1-22b
# 这里指向你想要推理的图片文件夹
IMAGE_FOLDER=../data/ForgeryAnalysis_Stage_1_Test/Image/
DTE_FDM_OUTPUT=./result/batch_results.jsonl
MFLM_OUTPUT_DIR=./result/masks_1

echo "Running Phase 2..."
pip install -q transformers==4.28.0  > /dev/null 2>&1
CUDA_VISIBLE_DEVICES=0 \
python ./MFLM/batch_cli_MFLM.py \
    --version ${WEIGHT_PATH}/MFLM \
    --DTE-FDM-output ${DTE_FDM_OUTPUT} \
    --MFLM-output ${MFLM_OUTPUT_DIR}