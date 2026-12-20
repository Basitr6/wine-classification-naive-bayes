![Wine cultivar classification](docs/cover.svg)

[![Project checks](https://github.com/Basitr6/wine-classification-naive-bayes/actions/workflows/project-checks.yml/badge.svg)](https://github.com/Basitr6/wine-classification-naive-bayes/actions/workflows/project-checks.yml) · [Portfolio](https://basitrehman.tech/) · [GitHub profile](https://github.com/Basitr6)

# Wine cultivar classification

Can 13 chemical measurements distinguish three grape cultivars? Gaussian Naive Bayes classified all 35 test samples correctly, but accuracy averaged **97.09% across five validation folds**. The difference illustrates how much a small test set can affect the headline score.

[Explore the executed notebook](wine_classification.ipynb) · [Python predictor](src/predict.py) · [Basit Rehman](https://basitrehman.tech)

## Experiment

From 178 samples, five were reserved for a separate demonstration. A stratified split of the remaining 173 produced 138 training and 35 test rows. Both splits use seed 42. The median imputer and classifier are fitted inside each training fold. The table contains no missing values or duplicate rows.

| Evaluation | Result |
|---|---:|
| Training folds, mean accuracy | 97.09% |
| Holdout accuracy | 35/35 |
| Macro precision, recall and F1 | 1.00 each |
| Reserved demonstration | 5/5 |

![Confusion matrix showing correct counts of 12, 14 and 9](images/confusion_matrix.png)

## Run locally

With Python 3.11 in a virtual environment, run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python src/predict.py examples/sample.json
python -m jupyterlab wine_classification.ipynb
```

The example is reserved row 102 and should print `Cultivar 2`. Copy the JSON file and replace its values with measurements in the original dataset units. Keep all 13 keys. Each invocation fits the same training split using the bundled dataset. The notebook also runs independently in Google Colab.

## Automated checks

Run `python verify_project.py` after installing the requirements. It checks the sample prediction, reordered keys, missing or extra fields and non-finite input.

## Where the model can fail

![Training feature correlations](images/correlation_heatmap.png)

Total phenols and flavanoids carry overlapping information. The model assumes conditional independence and can overstate confidence. All samples come from one region. The model always picks one of three known classes, even for an unfamiliar cultivar. It cannot estimate wine quality.

## Data credit

S. Aeberhard and M. Forina (1991), [Wine, UCI Machine Learning Repository](https://doi.org/10.24432/C5PC7J), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The notebook restores one-based cultivar labels from scikit-learn. The example reformats a record as JSON and omits its label.
