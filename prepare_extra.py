import os
import time
import numpy as np
from transformers import AutoTokenizer
from datasets import load_dataset

TOKENIZER_NAME = "gpt2"
TARGET_TOKENS = 2_000_000_000

SKIP_DOCS = 3_000_000


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.expanduser("~/hrpt_data"))
    args = parser.parse_args()

    out_path = os.path.join(args.data_dir, "train_extra.bin")

    if os.path.exists(out_path):
        n = len(np.memmap(out_path, dtype=np.uint16, mode="r"))
        print(f"Already exists: {n / 1e9:.3f}B tokens. Skipping.")
        return

    print(f"Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, cache_dir=args.data_dir)
    eos = tokenizer.eos_token_id

    print(f"Streaming FineWeb-Edu sample-10BT...")
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    print(f"Skipping first {SKIP_DOCS:,} documents (past existing ~2B tokens)...")
    ds = ds.skip(SKIP_DOCS)
    print("Skip complete. Collecting new tokens...")

    buf = []
    n_docs = 0
    t0 = time.time()
    for sample in ds:
        ids = tokenizer.encode(sample["text"], add_special_tokens=False)
        ids.append(eos)
        buf.extend(ids)
        n_docs += 1
        if n_docs % 50_000 == 0:
            elapsed = time.time() - t0
            pct = len(buf) / TARGET_TOKENS
            eta = (elapsed / pct) * (1 - pct) if pct > 0 else 0
            print(
                f"  {n_docs:,} docs  {len(buf) / 1e9:.3f}B / {TARGET_TOKENS / 1e9:.1f}B tokens"
                f"  {pct * 100:.1f}%  ETA {eta / 60:.0f}m",
                flush=True,
            )
        if len(buf) >= TARGET_TOKENS:
            break

    print(f"Total: {len(buf) / 1e9:.3f}B tokens from {n_docs:,} documents ({(time.time() - t0) / 60:.1f}m)")

    arr = np.array(buf, dtype=np.uint16)
    arr.tofile(out_path)
    print(f"train_extra.bin: {len(arr) / 1e9:.3f}B tokens {os.path.getsize(out_path) / 1e9:.1f}GB")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()