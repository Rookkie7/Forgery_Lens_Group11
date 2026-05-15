#export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64
## 2. 告诉 bitsandbytes 强制使用 CUDA 版本 (假设你的 CUDA 是 11.8)
#export BNB_CUDA_VERSION=118

WEIGHT_PATH=./weight/fakeshield-v1-22b
# 这里指向你想要推理的图片文件夹
IMAGE_FOLDER=../data/ForgeryAnalysis_Stage_1_Test/Image/
DTE_FDM_OUTPUT=./result/batch_results.jsonl
MFLM_OUTPUT_DIR=./result/masks_results

# 1. 运行第一阶段 (使用我们之前改好的支持文件夹的cli.py)
echo "Running Phase 1..."
pip install -q transformers==4.37.2  > /dev/null 2>&1
CUDA_VISIBLE_DEVICES=0 \
python -m llava.serve.batch_cli_DTE_FDM \
    --model-path ${WEIGHT_PATH}/DTE-FDM \
    --DTG-path ${WEIGHT_PATH}/DTG.pth \
    --image-path ${IMAGE_FOLDER} \
    --output-path ${DTE_FDM_OUTPUT} \
    --max_new_tokens 512\
    --debug