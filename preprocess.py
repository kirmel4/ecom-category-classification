import os

import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.environ.get("PROCESSED_DIR", os.path.join(DATA_DIR, "processed"))
TRAIN_IN = os.path.join(DATA_DIR, "train.parquet.snappy")
TEST_IN = os.path.join(DATA_DIR, "test.parquet.snappy")

TEXT_FIELDS = (
    "name",
    "description",
    "model",
    "type_prefix",
    "vendor",
)


def _concat_text(df):
    cols = [c for c in TEXT_FIELDS if c in df.columns]
    if not cols:
        raise KeyError("no text columns from " + str(TEXT_FIELDS))
    parts = []
    for c in cols:
        s = df[c].fillna("").astype(str)
        parts.append(s)
    out = parts[0]
    for s in parts[1:]:
        out = out + " " + s
    return out.str.strip()


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    train = pd.read_parquet(TRAIN_IN)
    test = pd.read_parquet(TEST_IN)
    n_train = len(train)
    n_test = len(test)
    train_out = pd.DataFrame(
        {
            "ID": np.arange(1, n_train + 1, dtype=np.int64),
            "text": _concat_text(train),
            "category_ind": train["category_ind"].astype(int),
        }
    )
    test_out = pd.DataFrame(
        {
            "ID": np.arange(1, n_test + 1, dtype=np.int64),
            "text": _concat_text(test),
        }
    )
    train_path = os.path.join(PROCESSED_DIR, "train_processed.parquet")
    test_path = os.path.join(PROCESSED_DIR, "test_processed.parquet")
    train_out.to_parquet(train_path, index=False)
    test_out.to_parquet(test_path, index=False)


if __name__ == "__main__":
    main()
