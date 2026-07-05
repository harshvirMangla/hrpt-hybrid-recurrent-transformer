import os
import numpy as np
from transformers import AutoTokenizer
from datasets import load_dataset

TOKENIZER_NAME = "gpt2"
TARGET_TOKENS = 100_000_000


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.expanduser("~/hrpt_data/finetune"))
    args = parser.parse_args()
    data_dir = args.data_dir
    os.makedirs(data_dir, exist_ok=True)

    train_bin = os.path.join(data_dir, "train.bin")
    val_bin = os.path.join(data_dir, "val.bin")

    if os.path.exists(train_bin) and os.path.exists(val_bin):
        n = len(np.memmap(train_bin, dtype=np.uint16, mode="r"))
        print(f"Already exists: {n/1e6:.1f}M tokens. Skipping.")
        return

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, cache_dir=data_dir)
    eos = tokenizer.eos_token_id

    print("Streaming Wikipedia (en, 20220301)...")
    ds = load_dataset("wikipedia", "20220301.en", split="train", streaming=True)

    buf = []
    n_docs = 0
    for sample in ds:
        text = sample.get("text", "").strip()
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        ids.append(eos)
        buf.extend(ids)
        n_docs += 1
        if n_docs % 10_000 == 0:
            print(f"{n_docs:,} articles, {len(buf)/1e6:.1f}M tokens", flush=True)
        if len(buf) >= TARGET_TOKENS:
            break

    print(f"Total: {len(buf)/1e6:.1f}M tokens from {n_docs:,} articles")

    arr = np.array(buf, dtype=np.uint16)
    split = int(len(arr) * 0.995)
    arr[:split].tofile(train_bin)
    arr[split:].tofile(val_bin)

    print(f"train.bin: {split/1e6:.1f}M tokens")
    print(f"val.bin:   {(len(arr)-split)/1e6:.1f}M tokens")
    print(f"Saved to {data_dir}")


if __name__ == "__main__":
    main()