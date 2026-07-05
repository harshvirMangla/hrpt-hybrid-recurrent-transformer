import argparse
import os
import time
import numpy as np
from transformers import AutoTokenizer
from datasets import load_dataset

TOKENIZER_NAME = "gpt2"
TARGET_TOKENS = 6_000_000_000
VAL_FRACTION = 0.005


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.expanduser("~/hrpt_data"))
    parser.add_argument("--target-tokens", type=int, default=TARGET_TOKENS)
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    train_bin = os.path.join(args.data_dir, "train.bin")
    val_bin = os.path.join(args.data_dir, "val.bin")

    if os.path.exists(train_bin) and os.path.exists(val_bin):
        train_len = len(np.memmap(train_bin, dtype=np.uint16, mode="r"))
        val_len = len(np.memmap(val_bin, dtype=np.uint16, mode="r"))
        existing = train_len + val_len
        print(f"Found: train {train_len / 1e9:.2f}B, val {val_len / 1e6:.0f}M, total {existing / 1e9:.2f}B tokens")
        if existing >= args.target_tokens:
            print(f"Already meets target ({args.target_tokens / 1e9:.1f}B). Skipping.")
            return
        print(f"Existing {existing / 1e9:.2f}B < target {args.target_tokens / 1e9:.1f}B - rebuilding...")

    print(f"Loading tokenizer: {TOKENIZER_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, cache_dir=args.data_dir)
    eos = tokenizer.eos_token_id

    assert tokenizer.vocab_size <= 50304, f"Tokenizer vocab {tokenizer.vocab_size} exceeds model VOCAB_SIZE=50304"

    print("Streaming FineWeb-Edu sample-10BT...")
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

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
            pct = len(buf) / args.target_tokens
            eta = (elapsed / pct) * (1 - pct) if pct > 0 else 0
            print(
                f"  {n_docs:,} docs  {len(buf) / 1e9:.3f}B / {args.target_tokens / 1e9:.1f}B tokens"
                f"  {pct * 100:.1f}%  ETA {eta / 60:.0f}m",
                flush=True,
            )
        if len(buf) >= args.target_tokens:
            break

    print(f"Total: {len(buf) / 1e9:.3f}B tokens from {n_docs:,} documents ({(time.time() - t0) / 60:.1f}m)")

    arr = np.array(buf, dtype=np.uint16)
    split = int(len(arr) * (1 - VAL_FRACTION))
    arr[:split].tofile(train_bin)
    arr[split:].tofile(val_bin)

    print(f"train.bin: {split / 1e9:.3f}B tokens, {os.path.getsize(train_bin) / 1e9:.1f}GB")
    print(f"val.bin: {(len(arr) - split) / 1e6:.0f}M tokens, {os.path.getsize(val_bin) / 1e6:.0f}MB")
    print(f"Saved to {args.data_dir}")


if __name__ == "__main__":
    main()
