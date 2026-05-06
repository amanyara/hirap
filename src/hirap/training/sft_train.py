"""
Phase 1b: SFT Training Script.

Fine-tunes Qwen-2.5-7B-Instruct on 50K teacher-distilled trajectories.
Uses swift for training with DeepSpeed ZeRO-2.
"""

import argparse
import json
import os
import sys


def main():
    parser = argparse.ArgumentParser(description="Phase 1: SFT Training")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/sft")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--nproc_per_node", type=int, default=8)
    parser.add_argument("--deepspeed", type=str, default="zero2")
    args = parser.parse_args()

    # For PaddleCloud: use torchrun + swift
    # This script generates the actual training command
    per_device_batch = args.batch_size // (args.nproc_per_node * args.gradient_accumulation_steps)
    if per_device_batch < 1:
        per_device_batch = 1
        args.gradient_accumulation_steps = args.batch_size // args.nproc_per_node

    cmd = f"""CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \\
torchrun \\
    --nproc_per_node={args.nproc_per_node} \\
    --master_port=6001 \\
    $(which swift) sft \\
    --model {args.model_path} \\
    --train_type full \\
    --dataset {args.data_path} \\
    --torch_dtype bfloat16 \\
    --num_train_epochs {args.epochs} \\
    --per_device_train_batch_size {per_device_batch} \\
    --learning_rate {args.learning_rate} \\
    --gradient_accumulation_steps {args.gradient_accumulation_steps} \\
    --warmup_ratio {args.warmup_ratio} \\
    --weight_decay {args.weight_decay} \\
    --max_length {args.max_length} \\
    --save_steps 500 \\
    --save_total_limit 3 \\
    --logging_steps 10 \\
    --output_dir {args.output_dir} \\
    --attn_impl flash_attn \\
    --deepspeed {args.deepspeed}"""

    print("[INFO] Generated training command:")
    print(cmd)
    print()

    # Execute
    ret = os.system(cmd)
    if ret != 0:
        print(f"[ERROR] Training failed with return code {ret}")
        sys.exit(1)
    else:
        print("[SUCCESS] SFT training completed.")


if __name__ == "__main__":
    main()
