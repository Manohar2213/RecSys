from __future__ import annotations

import json
import os
from typing import Dict

from recsys.config import ensure_artifacts_dir
from recsys.data import get_surprise_dataset, parse_movie_titles, persist_movies_artifact
from recsys.model import grid_search_best_params, evaluate_on_holdout, fit_full_and_dump


def main() -> None:
    ensure_artifacts_dir()
    print("[1/4] Loading dataset (MovieLens 100K)...")
    data = get_surprise_dataset()

    print("[2/4] Hyperparameter search (SVD)...")
    best_params, gs = grid_search_best_params(data)
    print(f"Best params: {best_params}")

    print("[3/4] Evaluating on 80/20 holdout...")
    rmse = evaluate_on_holdout(data, best_params)
    print(f"Holdout RMSE: {rmse:.4f}")

    print("[4/4] Training on full data and saving artifacts...")
    model_path = fit_full_and_dump(data, best_params)
    titles = parse_movie_titles()
    movies_csv = persist_movies_artifact(titles)

    # Persist a small metadata summary
    meta = {
        "best_params": best_params,
        "holdout_rmse": rmse,
        "model_path": os.path.abspath(model_path),
        "movies_csv": os.path.abspath(movies_csv),
    }
    meta_path = os.path.join("artifacts", "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Artifacts written:")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()


