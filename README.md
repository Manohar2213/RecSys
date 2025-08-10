## Movie Recommendation System (Flask + Surprise SVD)

A Flask web app that serves personalized Top-N movie recommendations using collaborative filtering (SVD) built with the Surprise library on the MovieLens 100K dataset.

### Highlights
- Algorithm: Matrix Factorization (SVD) with hyperparameter search
- Dataset: MovieLens 100K (auto-downloaded on first run)
- UI + API: Simple HTML/CSS front-end and a JSON endpoint
- Artifacts: Reproducible training via `train.py` with saved model and metadata in `artifacts/`

---

## Prerequisites
- Python 3.11 recommended. Using Python 3.13 on macOS may trigger SciPy/Surprise build issues.

macOS (Homebrew):
```bash
brew install python@3.11
# Python will be available at /opt/homebrew/bin/python3.11
```

Alternative (pyenv):
```bash
brew install pyenv
pyenv install 3.11.13
pyenv local 3.11.13
```

Windows/Linux: ensure Python 3.11 is installed and on PATH.

---

## Setup

1) Create and activate a virtual environment
```bash
# macOS/Linux (bash/zsh)
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Upgrade pip
```bash
pip install --upgrade pip
```

3) Install dependencies
Try the simple path first:
```bash
pip install -r requirements.txt
```
If that fails while building scikit-surprise or SciPy (common on some systems), use this fallback:
```bash
pip install "setuptools<70" "wheel<0.42" "cython<3" "numpy==1.26.4"
pip install --no-build-isolation scikit-surprise==1.1.3
pip install Flask==3.0.3 Jinja2==3.1.4 Werkzeug==3.0.3 itsdangerous==2.2.0 click==8.1.7 pandas==2.1.4 scikit-learn==1.3.2
```

---

## Train the model
This will download MovieLens 100K on first run (answer “Y” when prompted), run a small grid search for SVD hyperparameters, evaluate with RMSE on an 80/20 split, and save artifacts.
```bash
python train.py
```
Outputs written to `artifacts/`:
- `svd_model.pkl`: trained Surprise SVD model
- `movies.csv` and `movies.json`: movie id to title mapping
- `meta.json`: best params and evaluation metrics

---

## Run the web app
```bash
python app.py
# Open http://127.0.0.1:5000
```
Usage:
- Enter a valid `user_id` (e.g., 1–10) and `top_n` (default 10)
- View the Top-N movies with predicted scores

---

## API
Endpoint:
```
GET /api/recommendations?user_id=<id>&top_n=10
```
Example:
```bash
curl "http://127.0.0.1:5000/api/recommendations?user_id=1&top_n=5"
```
Sample response:
```json
{
  "user_id": 1,
  "results": [
    {"movieId": 50, "title": "Star Wars (1977)", "score": 4.321},
    {"movieId": 172, "title": "Empire Strikes Back, The (1980)", "score": 4.298}
  ]
}
```

---

## Configuration
- `recsys/config.py`:
  - `TOP_N_DEFAULT`: default number of recommendations
  - `ARTIFACTS_DIR`: output directory for model and metadata
- `recsys/model.py`:
  - Edit the SVD parameter grid in `grid_search_best_params`

---

## Project Structure
```
recsys/
  config.py        # constants and paths
  data.py          # dataset utils and artifacts
  model.py         # grid search, evaluation, model persistence
train.py           # orchestrates data load, search, eval, and artifact saving
app.py             # Flask web app (UI + JSON API)
templates/         # HTML templates
static/            # CSS
artifacts/         # generated after training (model, movies, meta)
```

---

## Troubleshooting
- Using Python 3.13 may cause SciPy/Surprise build failures (Fortran compiler missing, PEP517 issues). Prefer Python 3.11.
- If `pip install -r requirements.txt` fails on scikit-surprise:
  - Install build prerequisites and scikit-surprise without isolation as shown in the fallback commands.
- If the first training run prompts to download MovieLens 100K: answer `Y`.
- If the app shows “Model not found”, run `python train.py` first.

---

## Methodology (Brief)
- Paradigm: Collaborative Filtering (CF) using SVD
- Preprocessing: Surprise handles rating normalization; titles parsed from `u.item`
- Hyperparameters: Grid search over `n_factors`, `reg_all`, `lr_all`, `n_epochs`
- Metric: RMSE on holdout split (typical around 0.87–0.95 depending on grid and seed)

---

## Packaging (ZIP)
```bash
zip -r MovieRecsys.zip . -x "*.venv*" -x "__pycache__/*" -x ".DS_Store"
```

---

## Citations
- Ricci, F., Rokach, L., & Shapira, B. (2015). Recommender Systems Handbook.
- Burke, R. (2002). Hybrid Recommender Systems: Survey and Experiments.
- Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context.
