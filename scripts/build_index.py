"""
Build FAISS index using 8 GPUs in parallel.

Splits the corpus into N chunks, encodes each on a separate GPU,
then merges into a single FAISS index.
"""

import argparse
import json
import os
import time
from multiprocessing import Process

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel


def encode_chunk(
    gpu_id: int,
    model_path: str,
    texts: list,
    output_path: str,
    batch_size: int = 512,
):
    """Encode a chunk of texts on a specific GPU."""
    device = f"cuda:{gpu_id}"
    print(f"[GPU {gpu_id}] Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path).to(device).eval()

    all_embeddings = []
    total = len(texts)

    print(f"[GPU {gpu_id}] Encoding {total} passages...")
    with torch.no_grad():
        for i in range(0, total, batch_size):
            batch = texts[i:i + batch_size]
            inputs = tokenizer(
                batch, padding=True, truncation=True,
                max_length=512, return_tensors="pt"
            ).to(device)
            outputs = model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0, :]
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
            all_embeddings.append(embeddings.cpu().numpy())

            if (i // batch_size) % 50 == 0:
                print(f"[GPU {gpu_id}] {i + len(batch)}/{total} ({100*(i+len(batch))/total:.1f}%)")

    all_embeddings = np.concatenate(all_embeddings, axis=0)
    np.save(output_path, all_embeddings)
    print(f"[GPU {gpu_id}] Done. Saved {all_embeddings.shape} to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Build FAISS index with multi-GPU")
    parser.add_argument("--model_path", type=str, default="../models/BAAI/bge-large-en-v1.5")
    parser.add_argument("--corpus_path", type=str, default="../data/FlashRAG_datasets/retrieval-corpus/wiki18_100w.jsonl")
    parser.add_argument("--output_path", type=str, default="../data/faiss.index")
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--tmp_dir", type=str, default="../data/tmp_embeddings")
    args = parser.parse_args()

    os.makedirs(args.tmp_dir, exist_ok=True)

    # Load corpus
    print("[INFO] Loading corpus...")
    t0 = time.time()
    texts = []
    with open(args.corpus_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            texts.append(item.get("contents", item.get("text", "")))
    print(f"[INFO] Loaded {len(texts)} passages in {time.time()-t0:.1f}s")

    # Split into chunks
    chunk_size = (len(texts) + args.num_gpus - 1) // args.num_gpus
    chunks = [texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)]
    print(f"[INFO] Split into {len(chunks)} chunks of ~{chunk_size} each")

    # Encode in parallel
    print(f"[INFO] Starting parallel encoding on {args.num_gpus} GPUs...")
    t1 = time.time()
    processes = []
    for gpu_id, chunk in enumerate(chunks):
        chunk_path = os.path.join(args.tmp_dir, f"chunk_{gpu_id}.npy")
        p = Process(
            target=encode_chunk,
            args=(gpu_id, args.model_path, chunk, chunk_path, args.batch_size),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    encode_time = time.time() - t1
    print(f"[INFO] Encoding done in {encode_time:.1f}s ({encode_time/60:.1f}min)")

    # Merge embeddings and build FAISS index
    print("[INFO] Merging embeddings and building FAISS index...")
    import faiss

    all_embeddings = []
    for gpu_id in range(len(chunks)):
        chunk_path = os.path.join(args.tmp_dir, f"chunk_{gpu_id}.npy")
        emb = np.load(chunk_path)
        all_embeddings.append(emb)
        print(f"  Loaded chunk {gpu_id}: {emb.shape}")

    all_embeddings = np.concatenate(all_embeddings, axis=0).astype(np.float32)
    print(f"[INFO] Total embeddings: {all_embeddings.shape}")

    dim = all_embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(all_embeddings)

    faiss.write_index(index, args.output_path)
    print(f"[INFO] Index saved to {args.output_path} ({index.ntotal} vectors, dim={dim})")

    # Cleanup tmp files
    for gpu_id in range(len(chunks)):
        os.remove(os.path.join(args.tmp_dir, f"chunk_{gpu_id}.npy"))
    os.rmdir(args.tmp_dir)

    total_time = time.time() - t0
    print(f"\n[SUCCESS] Total time: {total_time:.1f}s ({total_time/60:.1f}min)")


if __name__ == "__main__":
    main()
