# Smart ML Dataset Analyzer

A Django web app that takes any CSV, works out whether the last column is a classification or regression target, runs a full preprocessing pipeline, trains and compares nine models, and returns the best one with feature importances, a confusion matrix, a ROC curve and a PDF report. A built-in chat assistant can also write analysis code against the uploaded dataset and run it on the spot.

## What it does

1. **Upload a CSV.** The last column is treated as the target. Fewer than 15 distinct values counts as classification, otherwise regression.
2. **Preprocessing, automatic and logged back to the UI:** drops ID, index and rank columns and duplicate sales columns; drops rows with a missing target; IQR outlier removal on the target and on numeric features for regression; target encoding for categoricals with more than 20 values, label encoding below that; mean and mode imputation; pairwise multiply and ratio features from the first few numeric columns; `log1p` on the target when values exceed 1000; `StandardScaler`, then `SelectKBest` keeps the top 10 features.
3. **Model comparison.** Nine classifiers (Random Forest, Gradient Boosting, AdaBoost, Extra Trees, Decision Tree, Logistic Regression, KNN, SVM, Gaussian Naive Bayes) or nine regressors (the same tree and ensemble set plus Linear Regression, Ridge, Lasso). Classification ranks on 0.7 x weighted F1 plus 0.3 x accuracy, regression on R2. Everything is scored on one 80/20 split.
4. **Results in the browser.** Dataset overview, the preprocessing steps that were applied, the full score table, the winning model, top 5 feature importances, confusion matrix, and ROC/AUC for two-class targets.
5. **PDF report.** One click builds a ReportLab PDF with the overview and preprocessing tables, score comparison charts, feature importance chart, confusion matrix and ROC curve, plus a summary of any code the assistant ran.
6. **AI assistant.** A floating chat panel that receives the analysis summary as context. When it replies with a Python block, the block gets a **Run** button: the code executes in a separate persistent virtualenv with `df` already loaded from the uploaded CSV, missing imports are installed automatically, and the output or error comes back into the chat. A **PDF** button folds that snippet and its output into the report.

## Interface

One page, no navigation beyond it.

- **Upload card:** drag and drop zone plus file picker for `.csv`, upload progress bar, then the analysis runs.
- **Three summary cards:** data overview (rows, missing percentage, target column), best model (name, problem type, accuracy or R2), and the preprocessing steps that were applied.
- **Analysis Results row:** horizontal feature importance bars, an ROC curve panel, and a confusion matrix.
- **Download Report card:** builds and downloads `ML_Analysis_Report.pdf`.
- **Chat widget:** a floating button that opens a chat window with a maximise toggle.

The frontend is vanilla HTML, CSS and JS under `analyzer/templates` and `analyzer/static`. No build step, no frontend framework.

## Running it locally

Requires Python 3.10 or newer (3.12 or 3.13 is the safest choice for prebuilt pandas and NumPy wheels) and a virtualenv named `venv` in the project root. `run.bat` assumes that virtualenv already exists:

```bat
python -m venv venv
run.bat
```

`run.bat` activates the venv, installs `requirements.txt`, applies migrations and starts the Django development server at http://127.0.0.1:8000.

On macOS or Linux, the same steps by hand:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

The AI chat needs a local [Ollama](https://ollama.com) server with the `qwen3-coder` model:

```bash
ollama pull qwen3-coder
```

Without Ollama, upload, analysis, charts and the PDF report still work. Only the chat panel errors.

The code runner creates its own virtualenv at `~/.ml_analyzer_venv` on first use and installs pandas, NumPy, scikit-learn, matplotlib, seaborn, XGBoost, LightGBM and CatBoost into it, so the first **Run** takes a few minutes.

## Stack

- Django 6 and Django REST Framework, with all the logic in `analyzer/views.py`
- pandas, NumPy and scikit-learn for the pipeline and the models
- ReportLab for the PDF, with every chart drawn from ReportLab primitives, no image files
- Vanilla JS and CSS for the frontend
- SQLite, Django's default, unused for now
- Ollama with qwen3-coder for the assistant, optional

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Dashboard |
| POST | `/api/analyze/` | Upload a CSV, run the pipeline, return the results as JSON |
| POST | `/api/report/` | Build the PDF from the last analysis |
| POST | `/api/chat/` | Proxy a message to the local Ollama model |
| POST | `/api/execute/` | Run Python written by the assistant against the uploaded dataset |

## Limits

- **Development server, not a deployment.** `DEBUG` is on, `ALLOWED_HOSTS` is empty, `CORS_ALLOW_ALL_ORIGINS` is true, the secret key is in the repo, and there is no authentication. The Logout button is decorative.
- **One user at a time.** The analysis context is a module level dict, so two browsers uploading at once would overwrite each other's dataset.
- **`/api/execute/` runs arbitrary Python from the model on the host machine.** It is a local tool for a single trusted user, not something to expose.
- **Heuristics, not guarantees.** The target is assumed to be the last column, classification is guessed from a count of unique values, and some dropped columns are matched by name, which suits the datasets this was built against.
- **The scores are a baseline.** One 80/20 split, no cross-validation, no hyperparameter tuning, no class imbalance handling. A high number here means the pipeline ran, not that a model is ready for production.
- **Small leaks and clamps.** Target encoding is computed on the whole dataset before the split, which leaks a little target information into the features. Negative R2 is clamped to 0 in the ranking and the UI.
- **Charts are binary.** ROC and AUC appear only for two-class targets, and both the UI matrix and the PDF matrix are laid out for a 2x2 confusion matrix, so multi-class results show only a slice.
- **Repo hygiene.** `db.sqlite3`, `__pycache__` and `catboost_info` (left over from an experiment) are committed, there is no `.gitignore`, and `requirements.txt` has no pinned versions.
