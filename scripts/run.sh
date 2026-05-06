#!/bin/bash

set -x

# 参数与变量初始化
PHASE=${1:-"sft"}
IS_STANDALONE=${IS_STANDALONE:-1}
TRAIN_WORKSPACE=${TRAIN_WORKSPACE:-$(pwd)}
HOSTFILE="${TRAIN_WORKSPACE}/hostfile"

# 导出环境变量
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# 构造 MPI 基础参数
MPI_BASE_ARGS=(
    "orterun"
    "--allow-run-as-root"
    "-tag-output"
    "-timestamp-output"
    "--hostfile" "${HOSTFILE}"
    "-pernode"
    "--bind-to" "none"
    "-x" "PATH"
    "-x" "LD_LIBRARY_PATH"
    "-x" "PYTHONPATH"
    "-x" "NCCL_DEBUG=INFO"
)

# 判断运行模式
MPIRUN=""

if [[ "${IS_STANDALONE}" -eq 1 ]]; then
    echo "[INFO] Running in Standalone mode."
    MPIRUN=""
else
    echo "[INFO] Running in Distributed mode."

    if [[ ! -f "${HOSTFILE}" ]]; then
        echo "[ERROR] Hostfile not found at ${HOSTFILE}" >&2
        exit 1
    fi

    MASTER_ADDR=$(head -n 1 "${HOSTFILE}" | awk '{print $1}')
    MPI_BASE_ARGS+=("-x" "master=${MASTER_ADDR}")

    QUEUE_H_FLAG=${2:-0}
    if [[ "${QUEUE_H_FLAG}" -eq 1 ]]; then
        MPI_BASE_ARGS+=(
            "--mca" "btl_tcp_if_include" "bond0"
            "-x" "NCCL_IB_HCA=mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9,mlx5_bond_0"
            "-x" "NCCL_SOCKET_IFNAME=bond0"
            "-x" "NCCL_IB_GID_INDEX=3"
        )
    else
        MPI_BASE_ARGS+=(
            "--mca" "btl_tcp_if_include" "xgbe0"
            "-x" "NCCL_IB_DISABLE=1"
            "-x" "NCCL_SOCKET_IFNAME=xgbe0"
        )
    fi
    MPIRUN="${MPI_BASE_ARGS[*]}"
fi

# 执行前置脚本
echo "[INFO] Executing preparation scripts..."
${MPIRUN} bash /root/paddlejob/workspace/env_run/prepare_data.sh

# 执行训练主程序
echo "[INFO] Starting task: ${PHASE}..."
cd "${TRAIN_WORKSPACE}/env_run"

if [[ -n "${MPIRUN}" ]]; then
    ${MPIRUN} bash /root/paddlejob/workspace/env_run/train_${PHASE}.sh
else
    bash train_${PHASE}.sh
fi

echo "[SUCCESS] Task ${PHASE} finished."
