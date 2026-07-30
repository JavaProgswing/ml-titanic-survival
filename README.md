# Titanic Survival Prediction

A beginner-to-intermediate binary-classification project. It predicts whether a
passenger survived the Titanic from their class, sex, age, family size, fare, and
port of embarkation. The point of interest is handling **missing data** inside a
pipeline.

This project is educational only.

## Dataset

Download Kaggle's [Titanic dataset](https://www.kaggle.com/datasets/yasserh/titanic-dataset)
and place `Titanic-Dataset.csv` at:

```text
data/raw/Titanic-Dataset.csv
```

With the Kaggle CLI:

```bash
kaggle datasets download -d yasserh/titanic-dataset -p data/raw --unzip
```

The file has 891 rows. `Age` and `Embarked` have missing values; `Cabin` is
mostly empty and is dropped along with the `Name`, `Ticket`, and `PassengerId`
identifiers.

## Workflow

1. Load the raw CSV and remove exact duplicate rows.
2. Keep the predictive columns; drop identifiers and the mostly-empty `Cabin`.
3. Make a stratified 80/20 train/test split.
4. Impute missing numbers with the median and missing categories with the mode,
   then scale numbers and one-hot encode categories - all inside the pipeline so
   the imputers are fit on training data only.
5. Train logistic regression.
6. Compare against a majority-class dummy model.
7. Evaluate with accuracy, precision, recall, F1, a confusion matrix, and
   five-fold stratified cross-validation.

## Results

| Measurement | Result |
|---|---:|
| Dummy test accuracy (always died) | 61.5% |
| Logistic regression test accuracy | 80.4% |
| Test recall (survivors found) | 0.67 |
| CV mean accuracy | 80.2% |

Sex and passenger class carry most of the signal. Recall on survivors is lower
than precision - the model misses some survivors - which is the natural next
thing to tune.

## Run it

```bash
pip install -r requirements.txt
python main.py
```

The confusion matrix is written to `reports/figures/confusion_matrix.png`.

## Layout

```text
data/raw/         downloaded dataset (git-ignored - see Dataset above)
src/preprocess.py loading, cleaning, imputing column transformer
src/train.py      pipeline, training loop, evaluation, figure
src/evaluate.py   classification metric helpers
main.py           entry point
```

## Why this project

The missing-data companion to the sibling `ml-*` classifiers: it keeps the same
pipeline shape but adds median/mode imputation, which the earlier clean-dataset
projects never needed.
