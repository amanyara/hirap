#!/bin/bash

# Phase 2: GRPO RL Training - Constrained Hierarchical RL
# GPU: 8×A100/H100
# 预计运行时间: 3-5 天

WORKSPACE="/root/paddlejob/workspace/env_run"
# SFT checkpoint 作为 RL 初始化
MODEL_PATH="${WORKSPACE}/output/sft/checkpoint-final"
DATA_PATH="${WORKSPACE}/local_datasets/data/train/queries.jsonl"
OUTPUT_DIR="${WORKSPACE}/output/rl"

# PaddleCloud 环境变量
MASTER_ADDR=${POD_0_IP:-"localhost"}
MASTER_PORT=6001
NNODES=${PADDLE_TRAINERS_NUM:-1}
NODE_RANK=${PADDLE_TRAINER_ID:-0}
NPROC_PER_NODE=8

# 清理 MPI 残留环境变量
unset OMPI_COMM_WORLD_RANK
unset OMPI_COMM_WORLD_SIZE
unset OMPI_COMM_WORLD_LOCAL_RANK
unset OMPI_COMM_WORLD_LOCAL_SIZE

echo "--- GRPO RL Training Configuration ---"
echo "Master Address: $MASTER_ADDR"
echo "Node Rank: $NODE_RANK / Num Nodes: $NNODES"
echo "SFT Model: $MODEL_PATH"
echo "Data: $DATA_PATH"
echo "Output: $OUTPUT_DIR"
echo "Iterations: 2000, Group Size: 8, Batch: 64"
echo "---------------------------------------"

cd "${WORKSPACE}/env_run"

# RL 训练使用自定义训练脚本（非 swift sft）
# 需要同时运行 retrieval server 和 training loop

# Step 1: 启动 BGE 检索服务（后台）
echo "[INFO] Starting BGE retrieval server..."
python retrieval/serve.py \
    --model_path "${WORKSPACE}/local_models/bge-large-en-v1.5" \
    --index_path "${WORKSPACE}/local_datasets/data/index/faiss.index" \
    --corpus_path "${WORKSPACE}/local_datasets/data/corpus/passages.jsonl" \
    --port 8080 &
RETRIEVAL_PID=$!
sleep 10  # 等待服务启动

# Step 2: 启动 GRPO 训练
echo "[INFO] Starting GRPO training..."
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    --nproc_per_node=$NPROC_PER_NODE \
    training/grpo_train.py \
    --model_path $MODEL_PATH \
    --data_path $DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --iterations 2000 \
    --group_size 8 \
    --rollout_batch_size 64 \
    --policy_lr 1e-6 \
    --lagrange_lr 5e-3 \
    --kl_coeff 0.01 \
    --budget 5 \
    --gradient_accumulation_steps 4

# 清理
kill $RETRIEVAL_PID 2>/dev/null

echo "[SUCCESS] GRPO RL training completed. Output: $OUTPUT_DIR"
