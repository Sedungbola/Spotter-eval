# Solution

Predicts freight rates with an additive log-rate model plus LightGBM on its residuals. See `report.docx` for validation.

## Run

Use Python 3.12, from the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-solution.txt
python predict.py       # writes validation_predictions.csv, fills december-chart-inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
python backtest.py      # writes results/backtest.csv
python compare_models.py  # writes results/model_comparison.csv
python tune_trees.py    # writes results/tuning.csv and results/tuned_params.json
python prediction_ranges.py  # writes results/prediction_ranges.csv and results/range_check.csv
python plot_models.py   # writes results/model_comparison.png
python make_report.py   # writes report.docx
```

LightGBM on macOS may need `brew install libomp`.

Data files are found either in the repository root under their supplied names
(`train-test.csv`) or in the layout the brief uses (`data/train_test.csv`). For the
second, pass `data/december_chart_inputs.csv` to `score.py`.

## Files

- `freight_model.py`: cleaning, features and models
- `backtest.py`: forward-in-time, unseen-city and random splits
- `compare_models.py`, `plot_models.py`: XGBoost, LightGBM and Random Forest against the final model
- `tune_trees.py`: tunes the three tree models on January-June and tests them on later months
- `prediction_ranges.py`: 90% ranges for each prediction, checked on September-October
- `predict.py`: trains on all labelled data and writes predictions
- `make_report.py`: builds the report
