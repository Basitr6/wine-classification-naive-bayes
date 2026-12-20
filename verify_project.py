import json
from pathlib import Path
from src.predict import predict_cultivar

sample = json.loads(Path("examples/sample.json").read_text())
assert predict_cultivar(sample) == 2
assert predict_cultivar(dict(reversed(list(sample.items())))) == 2
for bad in [{}, {**sample, "unexpected": 1}, {**sample, "alcohol": float("nan")}]:
    try:
        predict_cultivar(bad)
    except ValueError:
        continue
    raise AssertionError("Expected invalid measurements to be rejected")
print("Prediction, column order and input validation checks passed.")
