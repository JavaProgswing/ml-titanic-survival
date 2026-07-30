"""Load, clean, and preprocess the Titanic dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Titanic-Dataset.csv"
TARGET_COLUMN = "Survived"

NUMERIC_FEATURES = ["Age", "Fare", "SibSp", "Parch"]
CATEGORICAL_FEATURES = ["Pclass", "Sex", "Embarked"]
EXPECTED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]


def load_clean_data(
    data_path: Path = DEFAULT_DATA_PATH,
) -> tuple[pd.DataFrame, int]:
    """Load the raw CSV and remove exact duplicate rows.

    Name, Ticket, Cabin, and PassengerId are dropped: Cabin is mostly empty and
    the other three are identifiers with no predictive value. Missing Age and
    Embarked values are left in place and imputed inside the pipeline.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"Could not find the dataset at {data_path}")

    data = pd.read_csv(data_path)
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {missing_columns}")

    duplicate_count = int(data.duplicated().sum())
    clean_data = data.drop_duplicates().reset_index(drop=True)
    return clean_data, duplicate_count


def split_features_target(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return the passenger features X and survival target y."""
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = data[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Impute missing values, scale numbers, and one-hot encode categories."""
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )
