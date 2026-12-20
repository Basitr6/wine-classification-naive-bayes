"""Classify a JSON sample using the notebook training split."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

X, y = load_wine(as_frame=True, return_X_y=True)
y = y + 1
pool, _, labels, _ = train_test_split(X, y, test_size=5, stratify=y, random_state=42)
train, _, target, _ = train_test_split(pool, labels, test_size=.2, stratify=labels, random_state=42)
model = make_pipeline(SimpleImputer(strategy="median"), GaussianNB()).fit(train, target)


def predict_cultivar(values):
    if set(values) != set(X.columns):
        raise ValueError('Provide exactly the 13 named measurements')
    row = pd.DataFrame([values], columns=X.columns).astype(float)
    if not np.isfinite(row.values).all():
        raise ValueError('Measurements must be finite numbers')
    return int(model.predict(row)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    args = parser.parse_args()
    try:
        print("Cultivar", predict_cultivar(json.loads(args.sample.read_text())))
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))
