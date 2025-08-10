from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Tuple

import pandas as pd
from surprise import Dataset

from .config import DATASET_NAME, ensure_artifacts_dir


def get_surprise_dataset() -> Dataset:
    return Dataset.load_builtin(DATASET_NAME)


def get_movielens_root_dir() -> str:
    # Surprise stores builtins under ~/.surprise_data/{name}/{name}
    root = os.path.expanduser(os.path.join("~", ".surprise_data", DATASET_NAME, DATASET_NAME))
    if not os.path.exists(root):
        # Trigger download by accessing dataset once
        Dataset.load_builtin(DATASET_NAME)
    return root


def load_ratings_dataframe() -> pd.DataFrame:
    root = get_movielens_root_dir()
    udata_path = os.path.join(root, "u.data")
    df = pd.read_csv(
        udata_path,
        sep="\t",
        names=["userId", "movieId", "rating", "timestamp"],
        engine="python",
    )
    return df


def parse_movie_titles() -> Dict[int, str]:
    root = get_movielens_root_dir()
    uitem_path = os.path.join(root, "u.item")
    titles: Dict[int, str] = {}
    with open(uitem_path, "r", encoding="latin-1") as f:
        reader = csv.reader(f, delimiter="|")
        for row in reader:
            movie_id = int(row[0])
            title = row[1]
            titles[movie_id] = title
    return titles


def persist_movies_artifact(titles: Dict[int, str]) -> str:
    ensure_artifacts_dir()
    out_csv = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts", "movies.csv")
    # Write CSV with header
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["movieId", "title"])
        for mid, title in sorted(titles.items(), key=lambda x: x[0]):
            writer.writerow([mid, title])
    # Also write JSON for convenience
    out_json = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts", "movies.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(titles, f, ensure_ascii=False)
    return out_csv


def get_known_users_and_items(ratings_df: pd.DataFrame) -> Tuple[List[int], List[int]]:
    users = sorted(ratings_df["userId"].unique().tolist())
    items = sorted(ratings_df["movieId"].unique().tolist())
    return users, items


