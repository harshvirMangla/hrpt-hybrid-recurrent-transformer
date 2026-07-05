import os
import random
import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader

TOKENIZER_NAME = "gpt2"
VOCAB_SIZE = 50304

TRAIN_SOURCES = [
    ("HuggingFaceFW/fineweb-edu", "sample-10BT", 0.50),
    ("open-web-math/open-web-math", None, 0.15),
    ("bigcode/the-stack-dedup", None, 0.10),
    ("allenai/dolma", None, 0.20),
    ("teknium/OpenHermes-2.5", None, 0.05),
]


class BinaryTokenDataset(IterableDataset):
    def __init__(self, path: str, seq_len: int, seed: int = 42):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.seed = seed

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        n = len(self.data) - self.seq_len - 1
        while True:
            i = int(rng.integers(0, n))
            chunk = self.data[i: i + self.seq_len + 1].astype(np.int64)
            yield torch.from_numpy(chunk)


class StreamingTokenDataset(IterableDataset):
    def __init__(self, tokenizer, sources, seq_len: int, seed: int = 42):
        self.tokenizer = tokenizer
        self.sources = sources
        self.seq_len = seq_len
        self.seed = seed

    def __iter__(self):
        from datasets import load_dataset

        rng = random.Random(self.seed)
        eos = self.tokenizer.eos_token_id or 0
        iters = []
        for name, subset, weight in self.sources:
            n = max(1, round(weight * 20))
            for _ in range(n):
                try:
                    kwargs = dict(split="train", streaming=True, trust_remote_code=True)
                    ds = load_dataset(name, subset, **kwargs) if subset else load_dataset(name, **kwargs)
                    iters.append(iter(ds))
                except Exception:
                    pass

        if not iters:
            raise RuntimeError("No datasets loaded. Run prepare_data.py from the login node first.")

        buf = []
        while True:
            it = rng.choice(iters)
            try:
                sample = next(it)
            except StopIteration:
                continue
            text = sample.get("text") or sample.get("content") or sample.get("code") or ""
            if not text:
                continue
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            ids.append(eos)
            buf.extend(ids)
            while len(buf) >= self.seq_len + 1:
                yield torch.tensor(buf[: self.seq_len + 1], dtype=torch.long)
                buf = buf[self.seq_len + 1:]


class DummyDataset(IterableDataset):
    def __init__(self, vocab_size: int, seq_len: int):
        self.vocab_size = vocab_size
        self.seq_len = seq_len

    def __iter__(self):
        while True:
            yield torch.randint(0, self.vocab_size, (self.seq_len + 1,))


def build_dataloader(data_dir: str, batch_size: int, seq_len: int, use_dummy: bool = False):
    if use_dummy:
        train_ds = DummyDataset(VOCAB_SIZE, seq_len)
        val_ds = DummyDataset(VOCAB_SIZE, seq_len)
        return (
            DataLoader(train_ds, batch_size=batch_size, num_workers=0),
            DataLoader(val_ds, batch_size=batch_size, num_workers=0),
        )

    train_bin = os.path.join(data_dir, "train.bin")
    val_bin = os.path.join(data_dir, "val.bin")

    if os.path.exists(train_bin) and os.path.exists(val_bin):
        train_ds = BinaryTokenDataset(train_bin, seq_len, seed=42)
        val_ds = BinaryTokenDataset(val_bin, seq_len, seed=99)
        nw = 2
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, cache_dir=data_dir)
        train_ds = StreamingTokenDataset(tokenizer, TRAIN_SOURCES, seq_len, seed=42)
        val_ds = StreamingTokenDataset(tokenizer, TRAIN_SOURCES[:1], seq_len, seed=99)
        nw = 2

    train_dl = DataLoader(
        train_ds, batch_size=batch_size, num_workers=nw,
        pin_memory=True, persistent_workers=True, prefetch_factor=4,
    )
    val_dl = DataLoader(
        val_ds, batch_size=batch_size, num_workers=1,
        pin_memory=True, persistent_workers=True, prefetch_factor=4,
    )
    return train_dl, val_dl
