import os
import tempfile
import time

import joblib
import numpy as np
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_DIR = os.environ.get("DATA_DIR", os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.environ.get("PROCESSED_DIR", os.path.join(DATA_DIR, "processed"))
TRAIN_PATH = os.path.join(PROCESSED_DIR, "train_processed.parquet")
TEST_PATH = os.path.join(PROCESSED_DIR, "test_processed.parquet")
N_JOBS = 96
DEFAULTS = {
    "random_state": int(os.environ.get("RANDOM_STATE", "42")),
    "test_size": float(os.environ.get("TEST_SIZE", "0.2")),
    "max_features": int(os.environ.get("MAX_FEATURES", "50000")),
    "ngram_max": int(os.environ.get("NGRAM_MAX", "2")),
    "min_df": 3,
    "max_iter": 400,
    "alpha": float(os.environ.get("ALPHA", "0.0001")),
    "submission_path": os.environ.get(
        "SUBMISSION_PATH", os.path.join(DATA_DIR, "submission.csv")
    ),
}


def main(overrides=None, run_name=None):
    cfg = dict(DEFAULTS)
    if overrides:
        cfg.update(overrides)
    t0 = time.perf_counter()
    print("start: load processed parquet", flush=True)
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    print(
        f"loaded: train={len(train_df)} test={len(test_df)} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    X = train_df["text"]
    y = train_df["category_ind"]
    min_class = int(y.value_counts().min())
    stratify = y if min_class >= 2 else None
    t1 = time.perf_counter()
    print("split: train/val", flush=True)
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=cfg["test_size"],
        random_state=cfg["random_state"],
        stratify=stratify,
    )
    print(
        f"split done: train={len(X_train)} val={len(X_val)} in {time.perf_counter() - t1:.1f}s",
        flush=True,
    )
    clf = SGDClassifier(
        loss="hinge",
        alpha=cfg["alpha"],
        max_iter=cfg["max_iter"],
        tol=1e-3,
        class_weight="balanced",
        random_state=cfg["random_state"],
        n_jobs=N_JOBS,
    )
    pipeline = Pipeline(
        [
            (
                "count",
                CountVectorizer(
                    max_features=cfg["max_features"],
                    ngram_range=(1, cfg["ngram_max"]),
                    min_df=cfg["min_df"],
                    binary=True,
                ),
            ),
            ("clf", clf),
        ]
    )
    mlflow.set_experiment("product_category_train")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("data_dir", DATA_DIR)
        mlflow.log_param("processed_dir", PROCESSED_DIR)
        mlflow.log_param("random_state", cfg["random_state"])
        mlflow.log_param("test_size", cfg["test_size"])
        mlflow.log_param("max_features", cfg["max_features"])
        mlflow.log_param("ngram_max", cfg["ngram_max"])
        mlflow.log_param("alpha", cfg["alpha"])
        mlflow.log_param("min_df", cfg["min_df"])
        mlflow.log_param("max_iter", cfg["max_iter"])
        mlflow.log_param("n_jobs", N_JOBS)
        mlflow.log_param("vectorizer", "CountVectorizer(binary=True)")
        mlflow.log_param("classifier", "SGDClassifier")
        mlflow.log_param("stratify_split", stratify is not None)
        mlflow.log_param("min_class_count_full_train", min_class)
        if run_name:
            mlflow.log_param("run_name", run_name)
        t2 = time.perf_counter()
        print("fit: SGDClassifier", flush=True)
        pipeline.fit(X_train, y_train)
        print(f"fit done in {time.perf_counter() - t2:.1f}s", flush=True)
        t3 = time.perf_counter()
        print("predict: validation", flush=True)
        y_pred = pipeline.predict(X_val)
        print(f"val predict done in {time.perf_counter() - t3:.1f}s", flush=True)
        macro_f1 = f1_score(y_val, y_pred, average="macro")
        mlflow.log_metric("val_macro_f1", macro_f1)
        print(f"val_macro_f1={macro_f1:.5f}", flush=True)
        with tempfile.TemporaryDirectory() as td:
            model_path = os.path.join(td, "pipeline.joblib")
            joblib.dump(pipeline, model_path)
            mlflow.log_artifact(model_path, artifact_path="model")
        test_ids = test_df["ID"]
        t4 = time.perf_counter()
        print("predict: test", flush=True)
        test_pred = pipeline.predict(test_df["text"])
        print(f"test predict done in {time.perf_counter() - t4:.1f}s", flush=True)
        sub = pd.DataFrame(
            {"ID": test_ids.astype(np.int64), "category_ind": test_pred.astype(int)}
        )
        sub.to_csv(cfg["submission_path"], index=False)
        mlflow.log_artifact(cfg["submission_path"], artifact_path="submission")
        print(f"saved submission: {cfg['submission_path']}", flush=True)
        print(f"total train stage: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
