from __future__ import annotations

import os
from typing import Dict, Tuple

from surprise import SVD, Dataset, accuracy, dump
from surprise.model_selection import GridSearchCV, train_test_split

from .config import RANDOM_STATE, ensure_artifacts_dir


def grid_search_best_params(data: Dataset) -> Tuple[Dict, GridSearchCV]:
    param_grid = {
        "n_factors": [50, 100],
        "reg_all": [0.02, 0.05],
        "lr_all": [0.005],
        "n_epochs": [20],
    }
    gs = GridSearchCV(SVD, param_grid, measures=["rmse"], cv=3, n_jobs=-1, joblib_verbose=0)
    gs.fit(data)
    return gs.best_params["rmse"], gs


def evaluate_on_holdout(data: Dataset, best_params: Dict) -> float:
    trainset, testset = train_test_split(data, test_size=0.2, random_state=RANDOM_STATE)
    algo = SVD(
        n_factors=best_params.get("n_factors", 100),
        reg_all=best_params.get("reg_all", 0.02),
        lr_all=best_params.get("lr_all", 0.005),
        n_epochs=best_params.get("n_epochs", 20),
        random_state=RANDOM_STATE,
    )
    algo.fit(trainset)
    predictions = algo.test(testset)
    rmse = accuracy.rmse(predictions, verbose=False)
    return rmse


def fit_full_and_dump(data: Dataset, best_params: Dict) -> str:
    ensure_artifacts_dir()
    trainset = data.build_full_trainset()
    algo = SVD(
        n_factors=best_params.get("n_factors", 100),
        reg_all=best_params.get("reg_all", 0.02),
        lr_all=best_params.get("lr_all", 0.005),
        n_epochs=best_params.get("n_epochs", 20),
        random_state=RANDOM_STATE,
    )
    algo.fit(trainset)
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts", "svd_model.pkl")
    dump.dump(out_path, algo=algo)
    return out_path


