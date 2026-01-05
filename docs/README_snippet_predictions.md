## Optional: Standardized batch scoring output (`predictions.csv`)

UNiVA includes an optional utility script that generates a standardized inference output CSV.

### Generate predictions
```bash
python -m scripts.predict --config <your_config.yaml> --model <path/to/model.joblib> --input <path/to/input.csv> --validate
```

### Classification probabilities
Add `--include-proba` to include `proba_<class>` columns (when supported by the model).
