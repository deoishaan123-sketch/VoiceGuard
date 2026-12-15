# Evaluation harness

Put only lawful, consented, or licence-permitted audio in the category directories. Do not use the same item for calibration and held-out reporting.

1. Copy `manifests/baseline.example.json` to a new manifest.
2. Add one immutable item per audio file with its SHA-256, provenance, label, category, and split.
3. Start the FastAPI service and run:

```powershell
python run_evaluation.py manifests/baseline.json --output reports/baseline-results.json
```

The harness refuses files whose hash does not match the manifest and records raw API outputs. It does not manufacture or report accuracy, precision, recall, F1, AUC, false-positive rate, or latency claims.
