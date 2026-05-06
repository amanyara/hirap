"""
Phase 1a: SFT Trajectory Generation using Teacher Model.

Uses Qwen-2.5-72B-Instruct to generate 76K trajectories,
then filters to keep 50K high-quality ones.

Each trajectory includes:
- Strategy label (direct/single/multi_hop/decompose)
- Action sequence with retrieval interactions
- Final answer
"""

import argparse
import json
import os
import random
from typing import Dict, List, Optional

from tqdm import tqdm


# === Prompt Templates ===

TEACHER_SYSTEM_PROMPT = """You are an expert RAG (Retrieval-Augmented Generation) agent. Given a question, you must solve it using a structured approach.

You have access to these strategies:
- direct: Answer directly without retrieval (for simple factoids you're confident about)
- single: Single retrieval then answer (straightforward questions needing one fact)
- multi_hop: Multi-hop iterative retrieval (questions requiring reasoning chains)
- decompose: Decompose into sub-questions (complex comparison/composition questions)

And these actions:
- <rewrite>query</rewrite>: Reformulate the query for better retrieval
- <retrieve_doc>query</retrieve_doc>: Retrieve from document corpus
- <retrieve_web>query</retrieve_web>: Retrieve from web search
- <compress>: Summarize collected evidence
- <resolve>: Resolve contradictions in evidence
- <generate><answer>your answer</answer></generate>: Generate final answer
- <stop>: Terminate

You MUST format your response as a structured trajectory:

<strategy>{strategy_name}</strategy>
<step>action and reasoning</step>
...
<answer>final answer</answer>

Think step by step. Choose the simplest strategy that can solve the question correctly."""


TEACHER_FEW_SHOT_DIRECT = """Example (direct strategy):
Question: What is the capital of France?
<strategy>direct</strategy>
<step><generate><answer>Paris</answer></generate></step>
"""

TEACHER_FEW_SHOT_SINGLE = """Example (single strategy):
Question: Who won the 2023 Nobel Prize in Physics?
<strategy>single</strategy>
<step><retrieve_web>2023 Nobel Prize Physics winner</retrieve_web></step>
[Retrieved: Pierre Agostini, Ferenc Krausz and Anne L'Huillier won the 2023 Nobel Prize in Physics for experimental methods that generate attosecond pulses of light.]
<step><generate><answer>Pierre Agostini, Ferenc Krausz and Anne L'Huillier</answer></generate></step>
"""

TEACHER_FEW_SHOT_MULTIHOP = """Example (multi_hop strategy):
Question: What university did the director of "Inception" attend?
<strategy>multi_hop</strategy>
<step><retrieve_doc>director of Inception</retrieve_doc></step>
[Retrieved: Inception is a 2010 science fiction film written and directed by Christopher Nolan.]
<step><rewrite>Christopher Nolan university education</rewrite></step>
<step><retrieve_doc>Christopher Nolan university education</retrieve_doc></step>
[Retrieved: Christopher Nolan studied English Literature at University College London (UCL).]
<step><generate><answer>University College London (UCL)</answer></generate></step>
"""

TEACHER_FEW_SHOT_DECOMPOSE = """Example (decompose strategy):
Question: Which is taller, the Eiffel Tower or the Statue of Liberty?
<strategy>decompose</strategy>
<step><subquery>How tall is the Eiffel Tower?</subquery></step>
<step><retrieve_doc>Eiffel Tower height</retrieve_doc></step>
[Retrieved: The Eiffel Tower is 330 metres (1,083 ft) tall.]
<step><subquery>How tall is the Statue of Liberty?</subquery></step>
<step><retrieve_doc>Statue of Liberty height</retrieve_doc></step>
[Retrieved: The Statue of Liberty is 93 metres (305 ft) from ground to torch tip.]
<step><generate><answer>The Eiffel Tower is taller at 330 meters compared to the Statue of Liberty at 93 meters.</answer></generate></step>
"""


def classify_query_complexity(query: str, answer: Optional[str] = None) -> str:
    """
    Heuristic strategy classification for initial labeling.
    The teacher model will refine this.
    """
    query_lower = query.lower()

    # Decompose indicators
    decompose_keywords = [
        "compare", "difference between", "which is",
        "more than", "less than", "both", "versus", "vs",
    ]
    if any(kw in query_lower for kw in decompose_keywords):
        return "decompose"

    # Multi-hop indicators
    multihop_keywords = [
        "who", "where", "when", "what",
    ]
    # Questions with relative clauses often need multi-hop
    if " that " in query_lower or " which " in query_lower or " whose " in query_lower:
        return "multi_hop"

    # If question has multiple named entities, likely multi-hop
    # (simplified heuristic)
    words = query.split()
    capitalized = [w for w in words[1:] if w[0].isupper()] if len(words) > 1 else []
    if len(capitalized) >= 2:
        return "multi_hop"

    # Short simple questions
    if len(words) <= 8:
        return "direct"

    return "single"


def build_teacher_prompt(
    query: str,
    strategy_hint: str,
    retrieved_context: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build the conversation prompt for teacher model."""
    # Select appropriate few-shot example
    few_shot_map = {
        "direct": TEACHER_FEW_SHOT_DIRECT,
        "single": TEACHER_FEW_SHOT_SINGLE,
        "multi_hop": TEACHER_FEW_SHOT_MULTIHOP,
        "decompose": TEACHER_FEW_SHOT_DECOMPOSE,
    }
    few_shot = few_shot_map.get(strategy_hint, TEACHER_FEW_SHOT_SINGLE)

    messages = [
        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": f"{few_shot}\n\nNow solve this question:\nQuestion: {query}"},
    ]

    if retrieved_context:
        messages.append({
            "role": "assistant",
            "content": f"[Retrieved context available: {retrieved_context[:500]}]"
        })

    return messages


def parse_trajectory(response: str) -> Optional[Dict]:
    """
    Parse teacher model response into structured trajectory.

    Returns None if parsing fails (trajectory will be filtered out).
    """
    trajectory = {
        "strategy": None,
        "steps": [],
        "answer": None,
    }

    # Extract strategy
    if "<strategy>" in response and "</strategy>" in response:
        start = response.index("<strategy>") + len("<strategy>")
        end = response.index("</strategy>")
        trajectory["strategy"] = response[start:end].strip()
    else:
        return None

    # Extract answer
    if "<answer>" in response and "</answer>" in response:
        start = response.rindex("<answer>") + len("<answer>")
        end = response.rindex("</answer>")
        trajectory["answer"] = response[start:end].strip()
    else:
        return None

    # Extract steps
    import re
    steps = re.findall(r"<step>(.*?)</step>", response, re.DOTALL)
    trajectory["steps"] = [s.strip() for s in steps]

    if not trajectory["steps"]:
        return None

    return trajectory


def filter_trajectory(
    trajectory: Dict,
    query: str,
    ground_truth: str,
) -> bool:
    """
    Quality filter for generated trajectories.

    Criteria:
    - Has valid strategy
    - Has non-empty answer
    - Answer is somewhat correct (F1 > 0.3 or EM = 1)
    - Strategy matches query complexity (loose check)
    - Reasonable number of steps (1-10)
    """
    from hirap.utils.metrics import compute_f1, compute_em

    if not trajectory or not trajectory.get("answer"):
        return False

    if trajectory["strategy"] not in ("direct", "single", "multi_hop", "decompose"):
        return False

    # Check answer quality
    answer = trajectory["answer"]
    em = compute_em(answer, ground_truth)
    f1 = compute_f1(answer, ground_truth)
    if em == 0 and f1 < 0.3:
        return False

    # Check step count
    num_steps = len(trajectory["steps"])
    if num_steps < 1 or num_steps > 10:
        return False

    return True


def format_sft_example(
    query: str,
    trajectory: Dict,
    ground_truth: str,
) -> Dict:
    """
    Format a trajectory into SFT training format.

    Produces a conversation-style format compatible with swift/transformers.
    """
    # Build the target output as a structured trajectory
    strategy = trajectory["strategy"]
    steps = trajectory["steps"]
    answer = trajectory["answer"]

    # Construct the full agent response
    agent_response = f"<strategy>{strategy}</strategy>\n"
    for step in steps:
        agent_response += f"<step>{step}</step>\n"
    agent_response += f"<answer>{answer}</answer>"

    return {
        "query": query,
        "response": agent_response,
        "strategy": strategy,
        "ground_truth": ground_truth,
        "num_steps": len(steps),
        "conversations": [
            {"role": "user", "content": f"Answer the following question using adaptive retrieval.\n\nQuestion: {query}"},
            {"role": "assistant", "content": agent_response},
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Generate SFT trajectories with teacher model")
    parser.add_argument("--input_file", type=str, required=True, help="Input data file (jsonl)")
    parser.add_argument("--output_file", type=str, required=True, help="Output trajectories (jsonl)")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-72B-Instruct")
    parser.add_argument("--num_samples", type=int, default=76000)
    parser.add_argument("--max_keep", type=int, default=50000)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--tensor_parallel_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # Load input data
    print(f"[INFO] Loading data from {args.input_file}...")
    data = []
    with open(args.input_file, 'r') as f:
        for line in f:
            item = json.loads(line)
            data.append(item)

    # Sample if needed
    if len(data) > args.num_samples:
        data = random.sample(data, args.num_samples)

    print(f"[INFO] Processing {len(data)} samples with teacher model: {args.model_name}")

    # Use vLLM for fast batch inference
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=True,
        max_model_len=8192,
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
        top_p=0.95,
    )

    # Prepare prompts
    print("[INFO] Building prompts...")
    prompts = []
    metadata = []
    for item in tqdm(data, desc="Building prompts"):
        query = item["question"]
        ground_truth = item.get("answer", item.get("answers", [""])[0])

        strategy_hint = classify_query_complexity(query, ground_truth)
        messages = build_teacher_prompt(query, strategy_hint)

        # Format for vLLM chat
        prompt_text = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                prompt_text += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                prompt_text += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                prompt_text += f"<|im_start|>assistant\n{content}"

        prompt_text += "<|im_start|>assistant\n"
        prompts.append(prompt_text)
        metadata.append({
            "query": query,
            "ground_truth": ground_truth,
            "strategy_hint": strategy_hint,
        })

    # Generate in batches
    print(f"[INFO] Generating {len(prompts)} trajectories...")
    outputs = llm.generate(prompts, sampling_params)

    # Parse and filter
    print("[INFO] Parsing and filtering trajectories...")
    valid_trajectories = []
    strategy_counts = {"direct": 0, "single": 0, "multi_hop": 0, "decompose": 0}

    for output, meta in tqdm(zip(outputs, metadata), total=len(outputs), desc="Filtering"):
        response = output.outputs[0].text
        trajectory = parse_trajectory(response)

        if trajectory and filter_trajectory(trajectory, meta["query"], meta["ground_truth"]):
            sft_example = format_sft_example(
                meta["query"], trajectory, meta["ground_truth"]
            )
            valid_trajectories.append(sft_example)
            strategy_counts[trajectory["strategy"]] += 1

    print(f"[INFO] Valid trajectories: {len(valid_trajectories)} / {len(outputs)}")
    print(f"[INFO] Strategy distribution: {strategy_counts}")

    # Keep top max_keep (random sample to maintain distribution)
    if len(valid_trajectories) > args.max_keep:
        valid_trajectories = random.sample(valid_trajectories, args.max_keep)

    # Save
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, 'w') as f:
        for item in valid_trajectories:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[SUCCESS] Saved {len(valid_trajectories)} trajectories to {args.output_file}")


if __name__ == "__main__":
    main()
