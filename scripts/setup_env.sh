#!/bin/bash
set -e

# HiRAP 环境安装脚本 (PDC 机器)
# 使用 uv 管理 Python 环境

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "=== HiRAP Environment Setup ==="
echo "Project: $PROJECT_DIR"

# 1. 安装 uv
if ! command -v uv &> /dev/null; then
    echo "[INFO] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "[INFO] uv version: $(uv --version)"

# 2. 创建虚拟环境并安装依赖
cd "$PROJECT_DIR"

echo "[INFO] Creating venv and installing dependencies..."
uv venv .venv --python 3.11
source .venv/bin/activate

uv pip install -e .
uv pip install wandb pytest

echo ""
echo "=== Setup Complete ==="
echo "Activate with: source ${PROJECT_DIR}/.venv/bin/activate"
echo ""
echo "Available commands:"
echo "  hirap-data      - Download/preprocess datasets"
echo "  hirap-serve     - Start BGE retrieval server"
echo "  hirap-generate  - Generate SFT data (Phase 1a)"
echo "  hirap-sft       - SFT training (Phase 1b)"
echo "  hirap-rl        - GRPO RL training (Phase 2)"
echo "  hirap-eval      - Run evaluation"
