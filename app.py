from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Dict, List, Tuple

import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, url_for
from surprise import dump

from recsys.config import TOP_N_DEFAULT
from recsys.data import load_ratings_dataframe, parse_movie_titles


def create_app() -> Flask:
    app = Flask(__name__)

    # Load model
    model_path = os.path.join(os.path.dirname(__file__), "artifacts", "svd_model.pkl")
    if not os.path.exists(model_path):
        raise RuntimeError(
            "Model not found. Please run 'python train.py' to train and create artifacts." 
        )
    algo = dump.load(model_path)[1]

    # Load data
    ratings_df = load_ratings_dataframe()
    user_ids = set(ratings_df["userId"].astype(int).unique().tolist())
    all_movie_ids = ratings_df["movieId"].astype(int).unique().tolist()
    titles = parse_movie_titles()

    @lru_cache(maxsize=1024)
    def get_user_seen_movies(user_id: int) -> set:
        rows = ratings_df.loc[ratings_df["userId"] == user_id, "movieId"]
        return set(rows.astype(int).tolist())

    def top_n_recommendations(user_id: int, n: int = TOP_N_DEFAULT) -> List[Tuple[int, float]]:
        seen = get_user_seen_movies(user_id)
        candidates = [mid for mid in all_movie_ids if mid not in seen]
        predictions = []
        for movie_id in candidates:
            est = algo.predict(str(user_id), str(movie_id)).est
            predictions.append((movie_id, est))
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n]

    @app.route("/")
    def index():
        sample_users = sorted(list(user_ids))[:10]
        return render_template("index.html", sample_users=sample_users)

    @app.route("/recommend", methods=["POST"]) 
    def recommend():
        user_id_str = request.form.get("user_id", "").strip()
        top_n_str = request.form.get("top_n", str(TOP_N_DEFAULT)).strip()
        try:
            user_id = int(user_id_str)
            top_n = int(top_n_str)
        except ValueError:
            return render_template("results.html", error="Invalid input. IDs must be integers.")

        if user_id not in user_ids:
            return render_template("results.html", error=f"User ID {user_id} not found.")

        recs = top_n_recommendations(user_id, n=top_n)
        results = [
            {"movieId": mid, "title": titles.get(mid, str(mid)), "score": round(score, 3)}
            for mid, score in recs
        ]
        return render_template("results.html", user_id=user_id, results=results)

    @app.route("/api/recommendations")
    def api_recommendations():
        user_id_str = request.args.get("user_id", "").strip()
        top_n_str = request.args.get("top_n", str(TOP_N_DEFAULT)).strip()
        try:
            user_id = int(user_id_str)
            top_n = int(top_n_str)
        except ValueError:
            return jsonify({"error": "Invalid input. IDs must be integers."}), 400

        if user_id not in user_ids:
            return jsonify({"error": f"User ID {user_id} not found."}), 404

        recs = top_n_recommendations(user_id, n=top_n)
        results = [
            {"movieId": mid, "title": titles.get(mid, str(mid)), "score": round(score, 3)}
            for mid, score in recs
        ]
        return jsonify({"user_id": user_id, "results": results})

    @app.route("/about")
    def about():
        return render_template("about.html")

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True)


