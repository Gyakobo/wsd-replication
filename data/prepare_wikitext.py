"""
Download WikiText-103 (raw) and tokenize it with the GPT-2 BPE tokenizer, for the v2
second-corpus check (PROTOCOL.md, RQ18).

Writes data/wt103/train.bin and data/wt103/val.bin (uint16 token ids), like prepare.py does
for TinyStories. About 120M training tokens.

    python data/prepare_wikitext.py
"""

import os

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wt103")
NUM_PROC = max(1, (os.cpu_count() or 2) // 2)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")  # train / validation / test

    def tokenize(example):
        # each row is one line of an article (headings like " = Title = " included); lines keep
        # their newline, so concatenating the rows rebuilds the original text
        ids = enc.encode_ordinary(example["text"])
        return {"ids": ids, "len": len(ids)}

    for split, name in [("train", "train"), ("validation", "val")]:
        tok = ds[split].map(tokenize, remove_columns=["text"], num_proc=NUM_PROC,
                            desc=f"tokenizing {split}")
        total = int(np.sum(tok["len"], dtype=np.uint64))
        path = os.path.join(OUT_DIR, f"{name}.bin")
        arr = np.memmap(path, dtype=np.uint16, mode="w+", shape=(total,))
        n_shards, idx = 64, 0
        for i in tqdm(range(n_shards), desc=f"writing {path}"):
            shard = tok.shard(num_shards=n_shards, index=i, contiguous=True).with_format("numpy")
            if len(shard) == 0:
                continue
            lens = shard["len"]
            if int(np.sum(lens)) == 0:
                continue
            chunk = np.concatenate([x for x, n in zip(shard["ids"], lens) if n > 0])
            arr[idx: idx + len(chunk)] = chunk
            idx += len(chunk)
        arr.flush()
        print(f"{name}: {total:,} tokens")


if __name__ == "__main__":  # required on Windows because of num_proc
    main()
