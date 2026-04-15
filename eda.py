import os
import tempfile

import mlflow
import pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(DATA_DIR, "train.parquet.snappy")
TEST = os.path.join(DATA_DIR, "test.parquet.snappy")
TREE = os.path.join(DATA_DIR, "tree.csv")


def main():
    mlflow.set_experiment("product_category_eda")
    with mlflow.start_run():
        mlflow.log_param("data_dir", DATA_DIR)
        tree = pd.read_csv(TREE)
        n_cat = len(tree)
        mlflow.log_metric("tree_leaf_classes", n_cat)
        parts = tree["category"].str.split(" -> ", n=1, expand=True)
        mlflow.log_metric("tree_root_groups", parts[0].nunique())
        tree["name_depth"] = tree["category"].str.count(" -> ") + 1
        mlflow.log_metric("tree_max_name_depth", int(tree["name_depth"].max()))
        mlflow.log_metric("tree_min_name_depth", int(tree["name_depth"].min()))

        if os.path.isfile(TRAIN):
            train = pd.read_parquet(TRAIN)
            mlflow.log_metric("train_rows", len(train))
            mlflow.log_metric("train_cols", train.shape[1])
            if "category_ind" in train.columns:
                vc = train["category_ind"].value_counts()
                mlflow.log_metric("train_classes_observed", vc.size)
                mlflow.log_metric("train_min_class_count", int(vc.min()))
                mlflow.log_metric("train_max_class_count", int(vc.max()))
                mlflow.log_metric(
                    "train_imbalance_ratio",
                    float(vc.max() / max(vc.min(), 1)),
                )
            text_cols = [
                c
                for c in train.columns
                if train[c].dtype == object
                and c not in ("category_ind", "id", "ID", "url", "link", "image")
            ]
            for c in text_cols[:3]:
                lens = train[c].astype(str).str.len()
                mlflow.log_metric(f"train_len_mean_{c}", float(lens.mean()))
                mlflow.log_metric(f"train_len_median_{c}", float(lens.median()))
        else:
            mlflow.log_metric("train_rows", 0)

        if os.path.isfile(TEST):
            test = pd.read_parquet(TEST)
            mlflow.log_metric("test_rows", len(test))
        else:
            mlflow.log_metric("test_rows", 0)

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "tree_roots_counts.csv")
            tree.groupby(parts[0], as_index=False).size().rename(
                columns={"size": "n_leaves"}
            ).to_csv(p, index=False)
            mlflow.log_artifact(p, artifact_path="tables")


if __name__ == "__main__":
    main()
