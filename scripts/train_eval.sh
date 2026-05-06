#!/bin/bash

# 评估脚本 - 在 8 个 benchmark 上评估训练好的模型
# GPU: 2×A100 (推理即可)

WORKSPACE="/root/paddlejob/workspace/env_run"
MODEL_PATH="${WORKSPACE}/output/rl/checkpoint-2000"
DATA_DIR="${WORKSPACE}/local_datasets/data/eval"
OUTPUT_DIR="${WORKSPACE}/output/eval"

echo "--- Evaluation Configuration ---"
echo "Model: $MODEL_PATH"
echo "Data: $DATA_DIR"
echo "Output: $OUTPUT_DIR"
echo "Budgets for Pareto: 1, 2, 3, 5, 8"
echo "--------------------------------"

cd "${WORKSPACE}/env_run"

# 启动检索服务
echo "[INFO] Starting retrieval server..."
python retrieval/serve.py \
    --model_path "${WORKSPACE}/local_models/bge-large-en-v1.5" \
    --index_path "${WORKSPACE}/local_datasets/data/index/faiss.index" \
    --corpus_path "${WORKSPACE}/local_datasets/data/corpus/passages.jsonl" \
    --port 8080 &
RETRIEVAL_PID=$!
sleep 10

# 常规评估 (B=5)
echo "[INFO] Running standard evaluation (B=5)..."
python evaluation/evaluate.py \
    --model_path $MODEL_PATH \
    --data_dir $DATA_DIR \
    --output_dir "${OUTPUT_DIR}/standard" \
    --budget 5 \
    --datasets nq triviaqa hotpotqa musique 2wikimhqa frames bamboogle freshqa

# Pareto 分析 (仅核心数据集)
echo "[INFO] Running Pareto analysis..."
python evaluation/evaluate.py \
    --model_path $MODEL_PATH \
    --data_dir $DATA_DIR \
    --output_dir "${OUTPUT_DIR}/pareto" \
    --pareto \
    --pareto_budgets 1 2 3 5 8 \
    --datasets hotpotqa musique nq

kill $RETRIEVAL_PID 2>/dev/null

echo "[SUCCESS] Evaluation completed. Results: $OUTPUT_DIR"
