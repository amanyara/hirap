#!/bin/bash

# Phase 1b: SFT 训练 - Fine-tune Qwen-2.5-7B-Instruct on 50K trajectories
# GPU: 8×A100/H100 (DeepSpeed ZeRO-2)

WORKSPACE="/root/paddlejob/workspace/env_run"
MODEL_PATH="${WORKSPACE}/local_models/Qwen2.5-7B-Instruct"
DATA_PATH="${WORKSPACE}/local_datasets/data/sft/trajectories.jsonl"
OUTPUT_DIR="${WORKSPACE}/output/sft"

# PaddleCloud 环境变量
MASTER_ADDR=${POD_0_IP:-"localhost"}
MASTER_PORT=6001
NNODES=${PADDLE_TRAINERS_NUM:-1}
NODE_RANK=${PADDLE_TRAINER_ID:-0}
NPROC_PER_NODE=8

# 训练超参数
EPOCHS=3
LEARNING_RATE=2e-5
PER_DEVICE_BATCH=2
GRAD_ACC=8
# Total batch = NNODES * NPROC * PER_DEVICE * GRAD_ACC = 1*8*2*8 = 128
MAX_LENGTH=8192

# 清理 MPI 残留环境变量
unset OMPI_COMM_WORLD_RANK
unset OMPI_COMM_WORLD_SIZE
unset OMPI_COMM_WORLD_LOCAL_RANK
unset OMPI_COMM_WORLD_LOCAL_SIZE

echo "--- SFT Training Configuration ---"
echo "Master Address: $MASTER_ADDR"
echo "Node Rank: $NODE_RANK / Num Nodes: $NNODES"
echo "Model: $MODEL_PATH"
echo "Data: $DATA_PATH"
echo "Epochs: $EPOCHS, LR: $LEARNING_RATE"
echo "Batch: $PER_DEVICE_BATCH × $NPROC_PER_NODE × $GRAD_ACC = $((PER_DEVICE_BATCH * NPROC_PER_NODE * GRAD_ACC))"
echo "-----------------------------------"

cd "${WORKSPACE}/env_run"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    --nproc_per_node=$NPROC_PER_NODE \
    $(which swift) sft \
    --model $MODEL_PATH \
    --train_type full \
    --dataset $DATA_PATH \
    --torch_dtype bfloat16 \
    --num_train_epochs $EPOCHS \
    --per_device_train_batch_size $PER_DEVICE_BATCH \
    --learning_rate $LEARNING_RATE \
    --gradient_accumulation_steps $GRAD_ACC \
    --warmup_ratio 0.05 \
    --weight_decay 0.01 \
    --max_length $MAX_LENGTH \
    --save_steps 500 \
    --save_total_limit 3 \
    --logging_steps 10 \
    --output_dir $OUTPUT_DIR \
    --attn_impl flash_attn \
    --deepspeed zero2

echo "[SUCCESS] SFT training completed. Output: $OUTPUT_DIR"
