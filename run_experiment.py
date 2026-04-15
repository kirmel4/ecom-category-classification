import os
import subprocess
import zipfile

import eda
import preprocess
import train

DATA_DIR = os.environ.get("DATA_DIR", os.path.dirname(os.path.abspath(__file__)))
COMP_NAME = "production-ml-spring-2026"


def ensure_data():
    train_path = os.path.join(DATA_DIR, "train.parquet.snappy")
    test_path = os.path.join(DATA_DIR, "test.parquet.snappy")
    tree_path = os.path.join(DATA_DIR, "tree.csv")
    if all(os.path.isfile(p) for p in (train_path, test_path, tree_path)):
        return
    print("download: kaggle competition files", flush=True)
    subprocess.run(
        [
            "kaggle",
            "competitions",
            "download",
            "-c",
            COMP_NAME,
            "-p",
            DATA_DIR,
        ],
        check=True,
    )
    zip_path = os.path.join(DATA_DIR, f"{COMP_NAME}.zip")
    if os.path.isfile(zip_path):
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)
        os.remove(zip_path)
    missing = [p for p in (train_path, test_path, tree_path) if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"missing files after download: {missing}")


def main():
    ensure_data()
    eda.main()
    preprocess.main()
    train.main(
        {
            "max_features": 50000,
            "ngram_max": 2,
            "max_iter": 400,
            "alpha": 1e-4,
            "submission_path": os.path.join(DATA_DIR, "submission_base.csv"),
        },
        run_name="exp_base",
    )
    train.main(
        {
            "max_features": 90000,
            "ngram_max": 2,
            "max_iter": 400,
            "alpha": 5e-5,
            "submission_path": os.path.join(DATA_DIR, "submission_exp_a.csv"),
        },
        run_name="exp_a",
    )
    train.main(
        {
            "max_features": 130000,
            "ngram_max": 3,
            "max_iter": 400,
            "alpha": 3e-5,
            "submission_path": os.path.join(DATA_DIR, "submission_exp_b.csv"),
        },
        run_name="exp_b",
    )


if __name__ == "__main__":
    main()
