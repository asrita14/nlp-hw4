# analyze_stats_after.py
import os
import numpy as np
from transformers import T5TokenizerFast
from load_data import load_lines  # you already have this

DATA_DIR = "data"
tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")

# >>> SET THESE TO MATCH YOUR DATASET PREPROCESSING <<<
MAX_NL_LEN = 64      # or 128, depending on what you used
MAX_SQL_LEN = 256    # or whatever max target length you chose

def preprocess_nl(text):
    # mimic your encoder preprocessing
    ids = tokenizer.encode(
        text,
        add_special_tokens=True,
        max_length=MAX_NL_LEN,
        truncation=True,
    )
    return ids

def preprocess_sql(text):
    # mimic your decoder preprocessing (without shifting)
    ids = tokenizer.encode(
        text,
        add_special_tokens=True,
        max_length=MAX_SQL_LEN,
        truncation=True,
    )
    return ids

def compute_stats_after(split):
    nl_path = os.path.join(DATA_DIR, f"{split}.nl")
    sql_path = os.path.join(DATA_DIR, f"{split}.sql")

    nl_lines = load_lines(nl_path)
    sql_lines = load_lines(sql_path)

    nl_lengths = []
    sql_lengths = []
    nl_vocab = set()
    sql_vocab = set()

    for nl in nl_lines:
        ids = preprocess_nl(nl)
        nl_lengths.append(len(ids))
        nl_vocab.update(ids)

    for sql in sql_lines:
        ids = preprocess_sql(sql)
        sql_lengths.append(len(ids))
        sql_vocab.update(ids)

    print(f"=== {split.upper()} (after preprocessing) ===")
    print("Mean sentence length (NL):", np.mean(nl_lengths))
    print("Mean SQL length:", np.mean(sql_lengths))
    print("Vocabulary size (NL):", len(nl_vocab))
    print("Vocabulary size (SQL):", len(sql_vocab))

if __name__ == "__main__":
    compute_stats_after("train")
    compute_stats_after("dev")
