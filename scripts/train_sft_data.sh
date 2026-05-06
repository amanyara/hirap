#!/bin/bash

# Phase 1a: 使用 72B Teacher 模型生成 SFT 训练数据
# GPU: 8×A100/H100 (tensor parallel for 72B inference)

WORKSPACE="/root/paddlejob/workspace/env_run"
MODEL_PATH="${WORKSPACE}/local_models/Qwen2.5-72B-Instruct"
INPUT_DATA="${WORKSPACE}/local_datasets/data/train/queries.jsonl"
OUTPUT_FILE="${WORKSPACE}/local_datasets/data/sft/trajectories.jsonl"

echo "--- SFT Data Generation Configuration ---"
echo "Teacher Model: $MODEL_PATH"
echo "Input Data: $INPUT_DATA"
echo "Output: $OUTPUT_FILE"
echo "------------------------------------------"

cd "${WORKSPACE}/env_run"

mkdir -p "$(dirname ${OUTPUT_FILE})"

python training/generate_sft_data.py \
    --input_file "${INPUT_DATA}" \
    --output_file "${OUTPUT_FILE}" \
    --model_name "${MODEL_PATH}" \
    --num_samples 76000 \
    --max_keep 50000 \
    --temperature 0.7 \
    --max_new_tokens 2048 \
    --batch_size 64 \
    --tensor_parallel_size 8 \
    --seed 42

echo "[SUCCESS] SFT data generation completed."

# 上传结果到 AFS
if command -v hadoop &> /dev/null; then
    echo "[INFO] Uploading trajectories to AFS..."
    AFS_OUTPUT="afs://baihua.afs.baidu.com:9902/user/lightning/zhangyuhan08/exp/hirap/data/sft"
    hadoop fs -put "${OUTPUT_FILE}" "${AFS_OUTPUT}/"
fi
