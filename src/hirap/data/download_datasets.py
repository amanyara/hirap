"""
Dataset Download and Preprocessing Script.

Downloads and preprocesses all 8 evaluation datasets into unified JSONL format.
"""

import argparse
import json
import os
import random
from typing import Dict, List

# Dataset sources and processing functions


def download_and_process_nq(output_dir: str):
    """Natural Questions - test split (3,610 samples)."""
    # NQ is available via HuggingFace datasets or direct download
    from datasets import load_dataset

    print("[INFO] Loading NQ...")
    ds = load_dataset("google-research-datasets/natural_questions", "default", split="validation")

    processed = []
    for item in ds:
        # NQ format: question, annotations with short_answers
        question = item["question"]["text"]
        answers = []
        for ann in item["annotations"]:
            for sa in ann["short_answers"]:
                # Extract text from token offsets
                start = sa["start_token"]
                end = sa["end_token"]
                tokens = item["document"]["tokens"]["token"][start:end]
                answer = " ".join(tokens)
                if answer:
                    answers.append(answer)
        if answers:
            processed.append({
                "question": question,
                "answers": list(set(answers)),
                "dataset": "nq",
            })

    # Keep test-size split
    if len(processed) > 3610:
        processed = random.sample(processed, 3610)

    save_jsonl(processed, os.path.join(output_dir, "nq.jsonl"))
    print(f"[INFO] NQ: {len(processed)} samples saved.")


def download_and_process_triviaqa(output_dir: str):
    """TriviaQA - test split (11,313 samples)."""
    from datasets import load_dataset

    print("[INFO] Loading TriviaQA...")
    ds = load_dataset("trivia_qa", "unfiltered", split="validation")

    processed = []
    for item in ds:
        question = item["question"]
        answers = item["answer"]["aliases"] + [item["answer"]["value"]]
        answers = list(set(answers))
        processed.append({
            "question": question,
            "answers": answers,
            "dataset": "triviaqa",
        })

    if len(processed) > 11313:
        processed = random.sample(processed, 11313)

    save_jsonl(processed, os.path.join(output_dir, "triviaqa.jsonl"))
    print(f"[INFO] TriviaQA: {len(processed)} samples saved.")


def download_and_process_hotpotqa(output_dir: str):
    """HotpotQA - dev split (7,405 samples)."""
    from datasets import load_dataset

    print("[INFO] Loading HotpotQA...")
    ds = load_dataset("hotpot_qa", "fullwiki", split="validation")

    processed = []
    for item in ds:
        processed.append({
            "question": item["question"],
            "answers": [item["answer"]],
            "type": item["type"],
            "level": item["level"],
            "supporting_facts": {
                "title": item["supporting_facts"]["title"],
                "sent_id": item["supporting_facts"]["sent_id"],
            },
            "dataset": "hotpotqa",
        })

    save_jsonl(processed, os.path.join(output_dir, "hotpotqa.jsonl"))
    print(f"[INFO] HotpotQA: {len(processed)} samples saved.")


def download_and_process_musique(output_dir: str):
    """MuSiQue - dev split (2,417 answerable samples)."""
    from datasets import load_dataset

    print("[INFO] Loading MuSiQue...")
    ds = load_dataset("StonyBrookNLP/musique", split="validation")

    processed = []
    for item in ds:
        if item.get("answerable", True):
            processed.append({
                "question": item["question"],
                "answers": [item["answer"]],
                "decomposition": item.get("question_decomposition", []),
                "dataset": "musique",
            })

    save_jsonl(processed, os.path.join(output_dir, "musique.jsonl"))
    print(f"[INFO] MuSiQue: {len(processed)} samples saved.")


def download_and_process_2wikimhqa(output_dir: str):
    """2WikiMultiHopQA - dev split (12,576 samples)."""
    from datasets import load_dataset

    print("[INFO] Loading 2WikiMultiHopQA...")
    ds = load_dataset("xanhho/2WikiMultiHopQA", split="validation")

    processed = []
    for item in ds:
        processed.append({
            "question": item["question"],
            "answers": [item["answer"]],
            "type": item.get("type", ""),
            "dataset": "2wikimhqa",
        })

    save_jsonl(processed, os.path.join(output_dir, "2wikimhqa.jsonl"))
    print(f"[INFO] 2WikiMHQA: {len(processed)} samples saved.")


def download_and_process_frames(output_dir: str):
    """FRAMES - test split (824 samples)."""
    from datasets import load_dataset

    print("[INFO] Loading FRAMES...")
    ds = load_dataset("google/frames-benchmark", split="test")

    processed = []
    for item in ds:
        processed.append({
            "question": item["Prompt"],
            "answers": [item["Answer"]],
            "dataset": "frames",
        })

    save_jsonl(processed, os.path.join(output_dir, "frames.jsonl"))
    print(f"[INFO] FRAMES: {len(processed)} samples saved.")


def download_and_process_bamboogle(output_dir: str):
    """Bamboogle - test split (125 samples)."""
    from datasets import load_dataset

    print("[INFO] Loading Bamboogle...")
    ds = load_dataset("lighteval/bamboogle", split="test")

    processed = []
    for item in ds:
        processed.append({
            "question": item["question"],
            "answers": [item["answer"]],
            "dataset": "bamboogle",
        })

    save_jsonl(processed, os.path.join(output_dir, "bamboogle.jsonl"))
    print(f"[INFO] Bamboogle: {len(processed)} samples saved.")


def download_and_process_freshqa(output_dir: str):
    """FreshQA - full split (600 samples)."""
    from datasets import load_dataset

    print("[INFO] Loading FreshQA...")
    ds = load_dataset("freshllms/freshqa", split="train")

    processed = []
    for item in ds:
        answers = [item["answer"]]
        if item.get("answer_aliases"):
            answers.extend(item["answer_aliases"])
        processed.append({
            "question": item["question"],
            "answers": answers,
            "category": item.get("category", ""),
            "dataset": "freshqa",
        })

    if len(processed) > 600:
        processed = random.sample(processed, 600)

    save_jsonl(processed, os.path.join(output_dir, "freshqa.jsonl"))
    print(f"[INFO] FreshQA: {len(processed)} samples saved.")


def save_jsonl(data: List[Dict], path: str):
    """Save data as JSONL."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def prepare_training_data(eval_dir: str, output_path: str):
    """
    Prepare training queries from HotpotQA + MuSiQue for RL training.
    (These are the datasets used for both training and evaluation in the paper.)
    """
    print("[INFO] Preparing RL training data from HotpotQA + MuSiQue...")

    train_data = []

    # HotpotQA train split
    from datasets import load_dataset
    ds = load_dataset("hotpot_qa", "fullwiki", split="train")
    for item in ds:
        train_data.append({
            "question": item["question"],
            "answers": [item["answer"]],
            "dataset": "hotpotqa",
        })

    # MuSiQue train split
    ds = load_dataset("StonyBrookNLP/musique", split="train")
    for item in ds:
        if item.get("answerable", True):
            train_data.append({
                "question": item["question"],
                "answers": [item["answer"]],
                "dataset": "musique",
            })

    random.shuffle(train_data)
    save_jsonl(train_data, output_path)
    print(f"[INFO] Training data: {len(train_data)} samples saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Download and preprocess datasets")
    parser.add_argument("--output_dir", type=str, default="data/eval")
    parser.add_argument("--train_output", type=str, default="data/train/queries.jsonl")
    parser.add_argument("--datasets", type=str, nargs="+",
                        default=["nq", "triviaqa", "hotpotqa", "musique",
                                 "2wikimhqa", "frames", "bamboogle", "freshqa"])
    parser.add_argument("--prepare_train", action="store_true",
                        help="Also prepare RL training data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    dataset_processors = {
        "nq": download_and_process_nq,
        "triviaqa": download_and_process_triviaqa,
        "hotpotqa": download_and_process_hotpotqa,
        "musique": download_and_process_musique,
        "2wikimhqa": download_and_process_2wikimhqa,
        "frames": download_and_process_frames,
        "bamboogle": download_and_process_bamboogle,
        "freshqa": download_and_process_freshqa,
    }

    for name in args.datasets:
        if name in dataset_processors:
            try:
                dataset_processors[name](args.output_dir)
            except Exception as e:
                print(f"[ERROR] Failed to process {name}: {e}")
        else:
            print(f"[WARN] Unknown dataset: {name}")

    if args.prepare_train:
        prepare_training_data(args.output_dir, args.train_output)

    print("\n[SUCCESS] All datasets processed.")


if __name__ == "__main__":
    main()
