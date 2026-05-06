#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# 引入 pcp 工具
if [ -f "$SCRIPT_DIR/utils.sh" ]; then
    source "$SCRIPT_DIR/utils.sh"
else
    echo "Error: utils.sh not found!"
    exit 1
fi

# 定义变量
WORKSPACE="/root/paddlejob/workspace/env_run"
AFS_MOUNT_PATH="${WORKSPACE}/afs_models"
LOCAL_MODEL_PATH="${WORKSPACE}/local_models"
LOCAL_DATA_PATH="${WORKSPACE}/local_datasets"
AFS_MOUNT_DATA_PATH="${WORKSPACE}/afs_datasets"

# AFS 相关配置
AFS_USER="${AFS_USER:-lightning}"
AFS_PASS="${AFS_PASS:-a3Fj8nD6}"
AFS_REMOTE_MODEL_ADDR="afs://baihua.afs.baidu.com:9902/user/lightning/zhangyuhan08/models"
AFS_REMOTE_DATA_ADDR="afs://baihua.afs.baidu.com:9902/user/lightning/zhangyuhan08/exp/hirap"

# 初始化环境
echo "[INFO] Initializing directories..."
mkdir -p "${WORKSPACE}"/{afs_datasets,afs_models,local_datasets,local_models}

cd "${WORKSPACE}"

# 安装 Python 依赖
echo "[INFO] Installing Python dependencies..."
pip install rouge-score faiss-cpu omegaconf wandb -q

# 挂载 AFS 存储
echo "[INFO] Mounting AFS storage..."
if bash afs_mount.sh "${AFS_USER}" "${AFS_PASS}" "${AFS_MOUNT_PATH}/" "${AFS_REMOTE_MODEL_ADDR}"; then
    echo "[SUCCESS] AFS model storage mounted."
else
    echo "[WARN] AFS model mount failed, will try HuggingFace download."
fi

if bash afs_mount.sh "${AFS_USER}" "${AFS_PASS}" "${AFS_MOUNT_DATA_PATH}/" "${AFS_REMOTE_DATA_ADDR}"; then
    echo "[SUCCESS] AFS data storage mounted."
else
    echo "[WARN] AFS data mount failed."
fi

# 拷贝模型
SRC_MODEL_7B="${AFS_MOUNT_PATH}/Qwen2.5-7B-Instruct"
DEST_MODEL_7B="${LOCAL_MODEL_PATH}/Qwen2.5-7B-Instruct"

SRC_MODEL_72B="${AFS_MOUNT_PATH}/Qwen2.5-72B-Instruct"
DEST_MODEL_72B="${LOCAL_MODEL_PATH}/Qwen2.5-72B-Instruct"

SRC_BGE="${AFS_MOUNT_PATH}/bge-large-en-v1.5"
DEST_BGE="${LOCAL_MODEL_PATH}/bge-large-en-v1.5"

SRC_DEBERTA="${AFS_MOUNT_PATH}/deberta-v3-large"
DEST_DEBERTA="${LOCAL_MODEL_PATH}/deberta-v3-large"

# 根据阶段拷贝需要的模型
PHASE=${1:-"sft"}

echo "[INFO] Copying models for phase: ${PHASE}..."

if [ -d "${SRC_MODEL_7B}" ]; then
    pcp "${SRC_MODEL_7B}" "${DEST_MODEL_7B}"
fi

if [ -d "${SRC_BGE}" ]; then
    pcp "${SRC_BGE}" "${DEST_BGE}"
fi

if [ -d "${SRC_DEBERTA}" ]; then
    pcp "${SRC_DEBERTA}" "${DEST_DEBERTA}"
fi

# 72B 模型仅 sft_data 阶段需要
if [[ "${PHASE}" == "sft_data" ]] && [ -d "${SRC_MODEL_72B}" ]; then
    echo "[INFO] Copying 72B teacher model (this may take a while)..."
    pcp "${SRC_MODEL_72B}" "${DEST_MODEL_72B}"
fi

# 拷贝训练数据
SRC_DATA="${AFS_MOUNT_DATA_PATH}/data"
DEST_DATA="${LOCAL_DATA_PATH}"

if [ -d "${SRC_DATA}" ]; then
    echo "[INFO] Copying datasets..."
    pcp "${SRC_DATA}" "${DEST_DATA}"
fi

echo "[INFO] All preparation tasks completed."
