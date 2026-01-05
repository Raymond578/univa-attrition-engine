# UNiVA `predictions.csv` Standard Schema

This schema is **additive** and **non-breaking**: it only affects the format of the inference output CSV created by `scripts/predict.py`.

## Always present
- `row_id`
  - Uses the first configured `features.id_columns[0]` if available, otherwise the dataframe index.
- `y_pred`
  - Classification: predicted class label
  - Regression: predicted numeric value
- Traceability columns:
  - `domain`
  - `run_id`
  - `model_name`
  - `task_type`
  - `scored_at` (ISO timestamp)

## Optional (Classification)
- `proba_<class>` for each class label (only if `--include-proba` and the model supports `predict_proba`)

## Optional (If input includes target and `--include-truth`)
- `y_true`
- `correct` (classification) or `error` (regression)

## Optional (ID columns)
If `features.id_columns` includes multiple columns, additional ID columns (besides the primary `row_id`) are included for easier business consumption.

---

## Example commands

### Classification (include probabilities)
```bash
python -m scripts.predict \
  --config configs/student_dropout_classification.yaml \
  --model models/<domain>/<run_id>/model.joblib \
  --input data/raw/students_raw.csv \
  --include-proba \
  --validate
```

### Regression (include truth/error when input contains target)
```bash
python -m scripts.predict \
  --config configs/student_dropout_regression.yaml \
  --model models/<domain>/<run_id>/model.joblib \
  --input data/raw/students_raw.csv \
  --include-truth \
  --validate
```
