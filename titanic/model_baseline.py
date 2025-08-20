import os
from pathlib import Path
from typing import Final, List

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def resolve_dataset_path(filename: str) -> str:
    candidates = [
        Path(filename),
        Path(__file__).resolve().parent / filename,
        Path(__file__).resolve().parent / "processed" / filename,
        Path(__file__).resolve().parent.parent / filename,
        Path(__file__).resolve().parent.parent / "titanic" / "processed" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        f"Could not find {filename}. Tried: " + ", ".join(str(p) for p in candidates)
    )


def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)

    train_features_path: Final[str] = resolve_dataset_path("train_features.csv")
    df = pd.read_csv(train_features_path)

    if "Survived" not in df.columns:
        raise ValueError("Column 'Survived' not found in training data")

    target = df["Survived"].astype(int).values

    candidate_numeric: List[str] = [
        "Pclass",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "FamilySize",
        "IsAlone",
    ]
    candidate_categorical: List[str] = [
        "Sex",
        "Embarked",
        "Title",
    ]

    numeric_features = [c for c in candidate_numeric if c in df.columns]
    categorical_features = [c for c in candidate_categorical if c in df.columns]

    feature_columns = numeric_features + categorical_features
    X = df[feature_columns].copy()

    print("Using features:")
    print("Numeric:", numeric_features)
    print("Categorical:", categorical_features)
    print(f"Total features (pre-transform): {len(feature_columns)}")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                categorical_features,
            ),
        ],
        remainder="drop",
    )

    model = LogisticRegression(max_iter=1000, solver="liblinear")

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("clf", model),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, target, cv=cv, scoring="accuracy", n_jobs=None)

    print("CV accuracy per fold:", np.round(scores, 4))
    print(f"CV accuracy: mean={scores.mean():.4f} std={scores.std():.4f}")


if __name__ == "__main__":
    main()


