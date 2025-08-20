import warnings
from pathlib import Path
from typing import Final, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier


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


def build_preprocessor(numeric_features: List[str], categorical_features: List[str], scale_numeric: bool) -> ColumnTransformer:
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                categorical_features,
            ),
        ],
        remainder="drop",
    )
    return preprocessor


def try_import_xgboost() -> Optional[object]:
    try:
        import xgboost as xgb  # type: ignore
        return xgb
    except Exception:
        return None


def try_import_lightgbm() -> Optional[object]:
    try:
        import lightgbm as lgb  # type: ignore
        return lgb
    except Exception:
        return None


def evaluate_model(name: str, pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray) -> Tuple[str, np.ndarray]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    print(f"{name}: per-fold = {np.round(scores, 4)} | mean={scores.mean():.4f} std={scores.std():.4f}")
    return name, scores


def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    warnings.filterwarnings("ignore", category=FutureWarning)

    train_features_path: Final[str] = resolve_dataset_path("train_features.csv")
    df = pd.read_csv(train_features_path)
    if "Survived" not in df.columns:
        raise ValueError("Column 'Survived' not found in training data")

    y = df["Survived"].astype(int).values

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
    X = df[numeric_features + categorical_features].copy()

    print("Features:")
    print("  Numeric:", numeric_features)
    print("  Categorical:", categorical_features)

    results: list[Tuple[str, np.ndarray]] = []

    # Logistic Regression (baseline)
    lr_pre = build_preprocessor(numeric_features, categorical_features, scale_numeric=True)
    lr_model = LogisticRegression(max_iter=1000, solver="liblinear")
    lr_pipe = Pipeline(steps=[("preprocess", lr_pre), ("clf", lr_model)])
    results.append(evaluate_model("LogisticRegression", lr_pipe, X, y))

    # RandomForest
    rf_pre = build_preprocessor(numeric_features, categorical_features, scale_numeric=False)
    rf_model = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    rf_pipe = Pipeline(steps=[("preprocess", rf_pre), ("clf", rf_model)])
    results.append(evaluate_model("RandomForest", rf_pipe, X, y))

    # XGBoost / LightGBM (try XGB first)
    xgb = try_import_xgboost()
    if xgb is not None:
        xgb_pre = build_preprocessor(numeric_features, categorical_features, scale_numeric=False)
        xgb_model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
        xgb_pipe = Pipeline(steps=[("preprocess", xgb_pre), ("clf", xgb_model)])
        results.append(evaluate_model("XGBoost", xgb_pipe, X, y))
    else:
        lgb = try_import_lightgbm()
        if lgb is not None:
            lgb_pre = build_preprocessor(numeric_features, categorical_features, scale_numeric=False)
            lgb_model = lgb.LGBMClassifier(
                n_estimators=800,
                max_depth=-1,
                num_leaves=31,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="binary",
                random_state=42,
                n_jobs=-1,
            )
            lgb_pipe = Pipeline(steps=[("preprocess", lgb_pre), ("clf", lgb_model)])
            results.append(evaluate_model("LightGBM", lgb_pipe, X, y))
        else:
            print("Neither xgboost nor lightgbm found. Skipping gradient boosting model.")

    # Summary
    print("\nSummary (accuracy):")
    for name, scores in results:
        print(f"- {name}: mean={scores.mean():.4f} std={scores.std():.4f}")


if __name__ == "__main__":
    main()


