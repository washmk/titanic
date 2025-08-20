import os
from pathlib import Path
from typing import Final, List

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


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
	import xgboost as xgb  # Lazy import inside .venv

	pd.set_option("display.width", 220)
	pd.set_option("display.max_columns", None)

	train_features_path: Final[str] = resolve_dataset_path("train_features.csv")
	test_features_path: Final[str] = resolve_dataset_path("test_features.csv")

	train_df = pd.read_csv(train_features_path)
	test_df = pd.read_csv(test_features_path)

	if "Survived" not in train_df.columns:
		raise ValueError("Column 'Survived' not found in training data")
	if "PassengerId" not in test_df.columns:
		raise ValueError("Column 'PassengerId' not found in test data")

	y = train_df["Survived"].astype(int).values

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

	numeric_features = [c for c in candidate_numeric if c in train_df.columns]
	categorical_features = [c for c in candidate_categorical if c in train_df.columns]
	feature_columns = numeric_features + categorical_features

	X_train = train_df[feature_columns].copy()
	X_test = test_df[feature_columns].copy()

	preprocessor = ColumnTransformer(
		transformers=[
			("num", "passthrough", numeric_features),
			("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), categorical_features),
		],
		remainder="drop",
	)

	model = xgb.XGBClassifier(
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

	pipeline = Pipeline(steps=[
		("preprocess", preprocessor),
		("clf", model),
	])

	print("Fitting XGBoost on full train...")
	pipeline.fit(X_train, y)

	print("Predicting on test...")
	proba = pipeline.predict_proba(X_test)[:, 1]
	pred = (proba >= 0.5).astype(int)

	submission = pd.DataFrame({
		"PassengerId": test_df["PassengerId"].astype(int),
		"Survived": pred.astype(int),
	})

	# Save to project root as submission.csv
	out_path = Path.cwd() / "submission.csv"
	submission.to_csv(out_path, index=False)
	print(f"Saved submission to {out_path}")
	print(submission.head())


if __name__ == "__main__":
	main()


