# Freight Rate Prediction Challenge

## Solution by Samuel Edungbola

The model predicts September-October loads, after training only on January-August, with an average error of
**$32 per load (1.4%)**. Including the roughly 1.4% of loads with corrupted rates, the error is $88 (3.9%).

It beats XGBoost, LightGBM and Random Forest used alone, mainly because tree models cannot extend a price trend into
future months. Tuning the tree models did not close the gap.

![Error and variance by model](results/model_comparison.png)

- [Run instructions and files](SOLUTION.md)
- [Validation report](report.pdf)
- [Predictions](validation_predictions.csv), and the same with [90% ranges](results/prediction_ranges.csv)

The original challenge instructions follow.

See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions.

## What to do

1. Train and validate your model using `data/train_test.csv`.
2. Predict every load in `data/validation.csv`. Each load has a unique `load_id`.
3. Fill the matching `predicted_rate` values in `data/validation_predictions_template.csv` and save it as `validation_predictions.csv`.
4. Predict every row in `data/december_chart_inputs.csv` by filling its `predicted_rate` column.
5. Install the scorer requirements and run:

```bash
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer validates both files and creates `scorer_results/candidate_december.png`.

## Submit

- GitHub repository containing your code, dependencies, and run instructions
- `validation_predictions.csv`
- PDF or DOCX report containing your validation, data split approach and `candidate_december.png`
- 2-3 minute Loom link