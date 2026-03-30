#!/usr/bin/env python3
"""
Generate synthetic rewrites of FineWeb-Edu-dedup documents using VLLM + Qwen3-4B.

Selects a pool of `pool_size` unique documents (default 100k), shuffled with a
fixed seed, then generates `num_rewrites` completions per document.

Output: parquet shards written continuously to disk and pushed to a HuggingFace
dataset repo as each shard completes (uploads run in a background thread).

Usage:
    python scripts/generate_synthetic_rewrites.py \
        --output_dir /data/synthetic_rewrites \
        --hf_repo_id myorg/fineweb-edu-rewrites
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from huggingface_hub import HfApi, create_repo
from vllm import LLM, SamplingParams


# ── Prompt ─────────────────────────────────────────────────────────────────────
# Replace this template with your actual rewrite prompt before running.
# {text} is replaced with the document text.
REWRITE_PROMPT_TEMPLATE = """The following is a seed text that needs to be rewritten.  During the rewrite:
- Change the order of the paragraphs or thoughts so that the rewrite is structurally different from the original.  The rewrite and the original should be different on the sentence, document, and paragraph level.
- Do not summarize or use bullets.  Produce a faithful rewrite of the original document in the same style and tone as the original.  So code goes to code, math goes to math, and academic writing goes to academic writing.
- Make sure that the rewrite is not too close to the original.  Ensure that the Jaccard 2-gram distance is at least 0.6.
- Do not introduce new content into the rewrite.  It should be entirely grounded in the seed.
- Do not delete facts or content when creating the rewrite.  The rewrite should contain all of the information from the original.
- Do not comment on the instructions.  Simply output your rewrite inside of <<BEGIN_OF_TEXT>> your_rewrite <<END_OF_TEXT>>.
- Try to reword as much as possible to avoid exact n-gram overlap between the original and the rewrite.
- The rewrite should be at least as long as the seed text.
- If the seed text is very short (e.g. a single paragraph), focus on rewording rather than reordering.
- The rewrite must be in the same language as the seed text.

Seed text:

{text}"""


def build_prompt(text: str, tokenizer) -> str:
    """Format the rewrite prompt using the model's instruct chat template.

    The opening tag is appended after add_generation_prompt so the model
    continues directly with the rewrite body rather than re-emitting the tag.
    """
    user_content = REWRITE_PROMPT_TEMPLATE.format(text=text)
    messages = [{"role": "user", "content": user_content}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    # Prime output: model sees <<BEGIN_OF_TEXT>> as the start of its turn
    # and continues with the rewrite text directly.
    prompt += "<<BEGIN_OF_TEXT>>"
    return prompt


def extract_thinking_and_rewrite(raw: str) -> tuple[str, str]:
    """Parse the model completion into (thinking, rewrite).

    Expected format (thinking mode on):
        <think>...</think><<BEGIN_OF_TEXT>>rewrite<<END_OF_TEXT>>

    The prompt already ends with <<BEGIN_OF_TEXT>>, so if the model follows
    instructions the rewrite body comes right after that tag and before
    <<END_OF_TEXT>>.

    Returns (thinking, rewrite) where either may be an empty string if the
    corresponding section is absent.
    """
    think_open  = "<think>"
    think_close = "</think>"
    begin_tag   = "<<BEGIN_OF_TEXT>>"
    end_tag     = "<<END_OF_TEXT>>"

    # ── Extract thinking block ────────────────────────────────────────────────
    thinking = ""
    t_start = raw.find(think_open)
    t_end   = raw.find(think_close)
    if t_start != -1 and t_end != -1 and t_end > t_start:
        thinking = raw[t_start + len(think_open):t_end].strip()
        # Advance past the thinking block for rewrite extraction.
        raw_after_think = raw[t_end + len(think_close):]
    else:
        raw_after_think = raw

    # ── Extract rewrite ───────────────────────────────────────────────────────
    end = raw_after_think.find(end_tag)
    begin = raw_after_think.find(begin_tag)

    if begin != -1 and end != -1 and end > begin:
        # Model re-emitted the opening tag.
        rewrite = raw_after_think[begin + len(begin_tag):end].strip()
    elif end != -1:
        # Primary: prompt primed with <<BEGIN_OF_TEXT>>, so text starts immediately.
        rewrite = raw_after_think[:end].strip()
    elif begin != -1:
        # Opening tag present but no closing tag — take everything after it.
        rewrite = raw_after_think[begin + len(begin_tag):].strip()
    else:
        # Last resort: return everything remaining.
        rewrite = raw_after_think.strip()

    return thinking, rewrite


# ── Dataset helpers ─────────────────────────────────────────────────────────────

def load_and_select_pool(
    pool_size: int,
    shuffle_seed: int,
    hf_home: str,
    pool_indices_path: Path,
) -> tuple:
    """
    Load FineWeb-Edu-dedup, shuffle, select pool_size docs.
    Saves (or reloads) the selected indices to pool_indices_path for reproducibility.
    Returns (pool_dataset, pool_indices).
    """
    print("Loading FineWeb-Edu-dedup ...")
    dataset = load_dataset(
        "HuggingFaceTB/smollm-corpus",
        "fineweb-edu-dedup",
        split="train",
        cache_dir=hf_home,
    )

    if pool_indices_path.exists():
        print(f"Reloading pool indices from {pool_indices_path}")
        pool_indices = np.load(pool_indices_path)
        assert len(pool_indices) == pool_size, (
            f"Saved pool has {len(pool_indices)} indices but --pool_size={pool_size}"
        )
    else:
        rng = np.random.default_rng(shuffle_seed)
        all_indices = np.arange(len(dataset))
        rng.shuffle(all_indices)
        pool_indices = all_indices[:pool_size]
        np.save(pool_indices_path, pool_indices)
        print(f"Pool indices saved to {pool_indices_path}")

    pool = dataset.select(pool_indices)
    print(f"Pool: {len(pool):,} documents.")
    return pool, pool_indices


# ── HF Hub ──────────────────────────────────────────────────────────────────────

def upload_shard(
    api: HfApi,
    local_path: str,
    repo_id: str,
    shard_name: str,
    sentinel_path: Path,
):
    """Upload a single parquet shard to the HF Hub dataset repo, then write a sentinel."""
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=f"data/{shard_name}",
        repo_id=repo_id,
        repo_type="dataset",
    )
    sentinel_path.touch()
    print(f"  Uploaded {shard_name} → {repo_id}")


# ── Main ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--pool_size", type=int, default=100_000,
                   help="Number of unique documents sampled from FineWeb-Edu.")
    p.add_argument("--num_rewrites", type=int, default=100,
                   help="Rewrites generated per document.")
    p.add_argument("--shuffle_seed", type=int, default=0)
    p.add_argument("--docs_per_shard", type=int, default=100,
                   help="Documents per parquet shard "
                        "(rows_per_shard = docs_per_shard × num_rewrites).")
    p.add_argument("--output_dir", required=True,
                   help="Local directory for parquet shards.")
    p.add_argument("--hf_repo_id", default=None,
                   help="HuggingFace dataset repo for upload "
                        "(e.g. 'myorg/fineweb-edu-rewrites'). Omit to skip upload.")
    # Sampling
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.9)
    # VLLM engine
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    p.add_argument("--max_model_len", type=int, default=4096,
                   help="Max total sequence length (prompt + completion).")
    p.add_argument("--max_num_seqs", type=int, default=512,
                   help="Max concurrent sequences in the VLLM scheduler. "
                        "Higher → better GPU utilisation; lower → less memory pressure.")
    # Misc
    p.add_argument("--hf_home", default=os.environ.get("HF_HOME", "/data/hf_home"))
    p.add_argument("--upload_workers", type=int, default=2,
                   help="Background threads for HF Hub uploads.")
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── HF Hub setup ──────────────────────────────────────────────────────────
    api = None
    if args.hf_repo_id:
        api = HfApi()
        create_repo(args.hf_repo_id, repo_type="dataset", exist_ok=True)
        print(f"HF Hub target: https://huggingface.co/datasets/{args.hf_repo_id}")

    # ── Pool ──────────────────────────────────────────────────────────────────
    pool_indices_path = output_dir / "pool_indices.npy"
    pool, pool_indices = load_and_select_pool(
        args.pool_size, args.shuffle_seed, args.hf_home, pool_indices_path
    )
    # Upload the index file too so the dataset is fully reproducible.
    if api is not None and not (output_dir / "_pool_indices_uploaded").exists():
        api.upload_file(
            path_or_fileobj=str(pool_indices_path),
            path_in_repo="pool_indices.npy",
            repo_id=args.hf_repo_id,
            repo_type="dataset",
        )
        (output_dir / "_pool_indices_uploaded").touch()

    # ── VLLM ──────────────────────────────────────────────────────────────────
    print(f"Loading model {args.model} ...")
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=True,  # caches the shared prompt prefix across rewrites
    )
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
    )

    # ── Generation loop ───────────────────────────────────────────────────────
    num_shards = (args.pool_size + args.docs_per_shard - 1) // args.docs_per_shard
    upload_executor = ThreadPoolExecutor(max_workers=args.upload_workers)
    pending_uploads = []
    sentinels_dir = output_dir / "_uploaded"
    sentinels_dir.mkdir(exist_ok=True)

    for shard_idx in range(num_shards):
        shard_name = f"shard_{shard_idx:06d}.parquet"
        local_path = output_dir / shard_name
        sentinel_path = sentinels_dir / shard_name

        if local_path.exists():
            # Shard is on disk. Re-queue upload if it never completed.
            if api is not None and not sentinel_path.exists():
                print(f"[{shard_idx+1}/{num_shards}] {shard_name} on disk but not uploaded — re-queuing upload.")
                fut = upload_executor.submit(
                    upload_shard, api, str(local_path), args.hf_repo_id, shard_name, sentinel_path
                )
                pending_uploads.append(fut)
            else:
                print(f"[{shard_idx+1}/{num_shards}] {shard_name} already complete — skipping.")
            continue

        doc_start = shard_idx * args.docs_per_shard
        doc_end = min(doc_start + args.docs_per_shard, args.pool_size)
        shard_docs = pool.select(range(doc_start, doc_end))

        # Build flat prompt list: all num_rewrites prompts for doc_0, then doc_1, …
        # Having consecutive identical prompts lets prefix caching reuse KV entries.
        prompts = []
        meta = []  # (doc_idx_in_pool, rewrite_idx, original_fineweb_id, seed_text)
        for local_i, doc in enumerate(shard_docs):
            prompt = build_prompt(doc["text"], tokenizer)
            doc_idx = doc_start + local_i
            original_id = doc["id"] if "id" in shard_docs.column_names else str(doc_idx)
            for rewrite_idx in range(args.num_rewrites):
                prompts.append(prompt)
                meta.append((doc_idx, rewrite_idx, original_id, doc["text"]))

        print(
            f"[{shard_idx+1}/{num_shards}] Generating {len(prompts):,} rewrites "
            f"for docs {doc_start}–{doc_end - 1} ..."
        )
        outputs = llm.generate(prompts, sampling_params)

        # Collect records and tally tokens for throughput logging.
        records = []
        total_prompt_tok = total_completion_tok = 0
        for output, (doc_idx, rewrite_idx, original_id, seed_text) in zip(outputs, meta):
            completion = output.outputs[0]
            n_prompt = len(output.prompt_token_ids)
            n_completion = len(completion.token_ids)
            thinking, rewrite = extract_thinking_and_rewrite(completion.text)
            records.append({
                "doc_idx":          doc_idx,
                "rewrite_idx":      rewrite_idx,
                "original_id":      original_id,
                "seed_text":        seed_text,
                "thinking":         thinking,
                "text":             rewrite,
                "prompt_tokens":    n_prompt,
                "completion_tokens": n_completion,
            })
            total_prompt_tok    += n_prompt
            total_completion_tok += n_completion

        # Atomic write: write to a .tmp file then rename so a crash mid-write
        # never leaves a partial file that looks complete on resume.
        tmp_path = local_path.with_suffix(".parquet.tmp")
        pd.DataFrame(records).to_parquet(tmp_path, index=False)
        tmp_path.rename(local_path)
        print(
            f"  Saved {local_path.name} "
            f"({total_prompt_tok:,} prompt tok | {total_completion_tok:,} completion tok)"
        )

        # Kick off HF Hub upload in the background — don't block generation.
        if api is not None:
            fut = upload_executor.submit(
                upload_shard, api, str(local_path), args.hf_repo_id, shard_name, sentinel_path
            )
            pending_uploads.append(fut)

    # ── Wait for any remaining uploads ────────────────────────────────────────
    if pending_uploads:
        print(f"Waiting for {len(pending_uploads)} in-flight upload(s)...")
        for fut in as_completed(pending_uploads):
            fut.result()   # re-raises any upload exception

    upload_executor.shutdown(wait=True)
    print("All done.")


if __name__ == "__main__":
    main()
