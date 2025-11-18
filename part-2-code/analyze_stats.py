# analyze_stats.py
from transformers import T5TokenizerFast
from load_data import load_lines  # you already have this in load_data.py

import os
import numpy as np

DATA_DIR = "data"
tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")

def compute_stats(split):
    nl_path = os.path.join(DATA_DIR, f"{split}.nl")
    sql_path = os.path.join(DATA_DIR, f"{split}.sql")

    nl_lines = load_lines(nl_path)
    sql_lines = load_lines(sql_path)

    nl_lengths = []
    sql_lengths = []
    nl_vocab = set()
    sql_vocab = set()

    for nl in nl_lines:
        ids = tokenizer.encode(nl, add_special_tokens=True)
        nl_lengths.append(len(ids))
        nl_vocab.update(ids)

    for sql in sql_lines:
        ids = tokenizer.encode(sql, add_special_tokens=True)
        sql_lengths.append(len(ids))
        sql_vocab.update(ids)

    print(f"=== {split.upper()} (before preprocessing) ===")
    print("Number of examples:", len(nl_lines))
    print("Mean sentence length (NL):", np.mean(nl_lengths))
    print("Mean SQL length:", np.mean(sql_lengths))
    print("Vocabulary size (NL):", len(nl_vocab))
    print("Vocabulary size (SQL):", len(sql_vocab))


if __name__ == "__main__":
    compute_stats("train")
    compute_stats("dev")
