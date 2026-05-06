"""
Evaluation Pipeline for HiRAP.

Evaluates trained model on all 8 benchmarks:
- Metrics: EM, F1, Attribution Score, #Ret, kTok, Latency
- Supports Pareto analysis with varying budgets
"""

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
from tqdm import tqdm

from hirap.utils.metrics import compute_em_max, compute_f1_max


class Evaluator:
    """Evaluates HiRAP model on QA benchmarks."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        budget: int = 5,
        temperature: float = 0.1,
        max_episode_steps: int = 15,
    ):
        self.model_path = model_path
        self.device = device
        self.budget = budget
        self.temperature = temperature
        self.max_episode_steps = max_episode_steps

    def load_dataset(self, dataset_name: str, data_dir: str) -> List[Dict]:
        """Load evaluation dataset."""
        path = os.path.join(data_dir, f"{dataset_name}.jsonl")
        if not os.path.exists(path):
            # Try alternative paths
            path = os.path.join(data_dir, dataset_name, "test.jsonl")
            if not os.path.exists(path):
                path = os.path.join(data_dir, dataset_name, "dev.jsonl")

        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset not found: {dataset_name} in {data_dir}")

        data = []
        with open(path, 'r') as f:
            for line in f:
                item = json.loads(line)
                data.append(item)
        return data

    def evaluate_single(
        self,
        query: str,
        ground_truths: List[str],
    ) -> Dict:
        """Evaluate a single query (placeholder for actual model inference)."""
        # In practice: run EpisodeRunner with the trained model
        # For now: structure of the evaluation output
        start_time = time.time()

        # === Model inference would go here ===
        prediction = ""  # from EpisodeRunner.run_episode()
        evidence = []
        retrieval_count = 0
        token_count = 0

        latency = time.time() - start_time

        # Compute metrics
        em = compute_em_max(prediction, ground_truths)
        f1 = compute_f1_max(prediction, ground_truths)

        return {
            "prediction": prediction,
            "em": em,
            "f1": f1,
            "retrieval_count": retrieval_count,
            "token_consumption": token_count,
            "latency": latency,
            "evidence": evidence,
        }

    def evaluate_dataset(
        self,
        dataset_name: str,
        data: List[Dict],
        output_path: str,
    ) -> Dict:
        """Evaluate on a full dataset."""
        results = []
        metrics = {"em": [], "f1": [], "retrieval_count": [], "token_consumption": [], "latency": []}

        for item in tqdm(data, desc=f"Evaluating {dataset_name}"):
            query = item["question"]
            ground_truths = item.get("answers", [item.get("answer", "")])
            if isinstance(ground_truths, str):
                ground_truths = [ground_truths]

            result = self.evaluate_single(query, ground_truths)
            result["query"] = query
            result["ground_truths"] = ground_truths
            results.append(result)

            for k in metrics:
                metrics[k].append(result[k])

        # Aggregate
        summary = {
            "dataset": dataset_name,
            "num_samples": len(data),
            "budget": self.budget,
            "em": np.mean(metrics["em"]) * 100,
            "f1": np.mean(metrics["f1"]) * 100,
            "avg_retrieval_count": np.mean(metrics["retrieval_count"]),
            "avg_token_consumption": np.mean(metrics["token_consumption"]) / 1000,  # kTok
            "avg_latency": np.mean(metrics["latency"]),
        }

        # Save detailed results
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False)

        return summary

    def pareto_analysis(
        self,
        dataset_name: str,
        data: List[Dict],
        budgets: List[int] = [1, 2, 3, 5, 8],
        output_dir: str = "outputs/eval",
    ) -> Dict:
        """Run Pareto analysis with varying budgets."""
        pareto_results = {}

        for B in budgets:
            self.budget = B
            output_path = os.path.join(output_dir, f"{dataset_name}_B{B}.json")
            summary = self.evaluate_dataset(dataset_name, data, output_path)
            pareto_results[B] = summary
            print(f"  B={B}: EM={summary['em']:.1f}, #Ret={summary['avg_retrieval_count']:.1f}")

        # Compute PAUC (simplified: area under EM vs #Ret curve)
        ems = [pareto_results[B]["em"] for B in budgets]
        pauc = np.trapz(ems, budgets) / (max(budgets) - min(budgets))
        pauc_normalized = pauc / 100.0  # normalize to [0,1]

        return {
            "pareto_results": pareto_results,
            "pauc": pauc_normalized,
        }


def main():
    parser = argparse.ArgumentParser(description="HiRAP Evaluation")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="data/eval")
    parser.add_argument("--output_dir", type=str, default="outputs/eval")
    parser.add_argument("--datasets", type=str, nargs="+",
                        default=["nq", "triviaqa", "hotpotqa", "musique",
                                 "2wikimhqa", "frames", "bamboogle", "freshqa"])
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--pareto", action="store_true", help="Run Pareto analysis")
    parser.add_argument("--pareto_budgets", type=int, nargs="+", default=[1, 2, 3, 5, 8])
    args = parser.parse_args()

    evaluator = Evaluator(
        model_path=args.model_path,
        budget=args.budget,
    )

    all_summaries = []

    for dataset_name in args.datasets:
        print(f"\n=== Evaluating: {dataset_name} ===")
        try:
            data = evaluator.load_dataset(dataset_name, args.data_dir)
        except FileNotFoundError as e:
            print(f"  [SKIP] {e}")
            continue

        if args.pareto:
            pareto = evaluator.pareto_analysis(
                dataset_name, data, args.pareto_budgets, args.output_dir
            )
            print(f"  PAUC: {pareto['pauc']:.3f}")
        else:
            output_path = os.path.join(args.output_dir, f"{dataset_name}.json")
            summary = evaluator.evaluate_dataset(dataset_name, data, output_path)
            all_summaries.append(summary)
            print(f"  EM: {summary['em']:.1f}, F1: {summary['f1']:.1f}, "
                  f"#Ret: {summary['avg_retrieval_count']:.1f}")

    # Print overall results table
    if all_summaries:
        print("\n" + "=" * 80)
        print(f"{'Dataset':<15} {'EM':>6} {'F1':>6} {'#Ret':>6} {'kTok':>6} {'Lat':>6}")
        print("-" * 80)
        for s in all_summaries:
            print(f"{s['dataset']:<15} {s['em']:>6.1f} {s['f1']:>6.1f} "
                  f"{s['avg_retrieval_count']:>6.1f} "
                  f"{s['avg_token_consumption']:>6.1f} "
                  f"{s['avg_latency']:>6.2f}")
        print("=" * 80)

    # Save overall summary
    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, 'w') as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\n[SUCCESS] Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
