#!/bin/bash

set -x

# 环境与变量配置
ENV_FILE=".env"
TIMESTAMP=$(date +"%Y%m%d%H%M")

# 加载配置函数
load_env() {
    if [[ -f "$ENV_FILE" ]]; then
        echo "[INFO] Loading configuration from $ENV_FILE..."
        set -a
        source "$ENV_FILE"
        set +a
    else
        echo "[ERROR] Configuration file $ENV_FILE not found!" >&2
        exit 1
    fi
}

load_env

# 参数设置 - 根据任务阶段选择不同配置
PHASE=${1:-"sft"}  # sft, sft_data, rl, eval

case "$PHASE" in
    "sft_data")
        # Phase 1a: 72B 推理生成 SFT 数据
        QUEUE="search-moe-pretrain-gpu-hzz2-141g-8"
        NODES=1
        GPUS=8
        JOB_SUFFIX="hirap-sft-datagen"
        START_CMD="bash run.sh ${PHASE}"
        ;;
    "sft")
        # Phase 1b: 7B SFT 训练
        QUEUE="search-moe-pretrain-gpu-hzz2-141g-8"
        NODES=1
        GPUS=8
        JOB_SUFFIX="hirap-sft-train"
        START_CMD="bash run.sh ${PHASE}"
        ;;
    "rl")
        # Phase 2: GRPO RL 训练
        QUEUE="search-moe-pretrain-gpu-hzz2-141g-8"
        NODES=1
        GPUS=8
        JOB_SUFFIX="hirap-rl-train"
        START_CMD="bash run.sh ${PHASE}"
        ;;
    "eval")
        # 评估推理
        QUEUE="search-moe-pretrain-gpu-hzz2-141g-8"
        NODES=1
        GPUS=2
        JOB_SUFFIX="hirap-eval"
        START_CMD="bash run.sh ${PHASE}"
        ;;
    *)
        echo "[ERROR] Unknown phase: $PHASE. Use: sft_data, sft, rl, eval"
        exit 1
        ;;
esac

IMAGE_TEST="iregistry.baidu-int.com/lightning/modelscope-repo/modelscope:ubuntu22.04-cuda12.9.1-py311-torch2.8.0-vllm0.11.0-modelscope1.32.0-swift3.11.3-rsy"
JOB_NAME="${JOB_SUFFIX}-${TIMESTAMP}"

# 逻辑计算
STORAGE_TYPE="${HDFS_PATH%%:*}"
QUEUE_H_FLAG=$([[ "$QUEUE" == *"hzz2"* ]] && echo 1 || echo 0)
OUTPUT_DIR="${HDFS_OUTPUT}/hirap/${PHASE}/${TIMESTAMP}"
IS_STANDALONE=$(( NODES <= 1 ? 1 : 0 ))

# 生成配置文件
echo "[INFO] Generating config.ini for ${PHASE}..."
cat <<EOF > ./config.ini
mpi_on_k8s=1
mount_afs=true
storage_type=${STORAGE_TYPE}
force_reuse_output_path=True
FLAGS_rpc_deadline=3000000
fs_name=${HDFS_PATH}
fs_ugi=${UGI}
output_path=${OUTPUT_DIR}
EOF

# AFS 预处理
echo "[INFO] Creating HDFS directory: ${OUTPUT_DIR}"
hadoop fs -Dfs.default.name="${HDFS_PATH}" \
          -Dhadoop.job.ugi="${UGI}" \
          -mkdir "${OUTPUT_DIR}"

# 提交任务
echo "[INFO] Submitting job: ${JOB_NAME} (phase=${PHASE})..."
paddlecloud job --ak "${AK}" --sk "${SK}" \
    train \
    --job-name "${JOB_NAME}" \
    --job-conf "./config.ini" \
    --job-tags "search-gpt" \
    --job-scene "sft" \
    --model-domain "llm" \
    --group-name "${QUEUE}" \
    --start-cmd "${START_CMD}" \
    --file-dir "." \
    --job-version "custom-framework" \
    --image-addr "${IMAGE_TEST}" \
    --k8s-gpu-cards "${GPUS}" \
    --k8s-trainers "${NODES}" \
    --permission "group" \
    --algo-id "${ALGO_ID}" \
    --non-paddle-finish-date "2026-12-31" \
    --non-paddle-remark "hirap_reproduction" \
    --non-paddle-reason "HiRAP paper reproduction - ${PHASE}" \
    --is-standalone "${IS_STANDALONE}" \
    --output-path "${OUTPUT_DIR}"

echo "[SUCCESS] Job submitted: ${JOB_NAME}"
