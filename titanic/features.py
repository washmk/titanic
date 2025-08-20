import os
import re
from pathlib import Path
from typing import Final, Tuple

import pandas as pd


def resolve_dataset_path(filename: str) -> str:
	candidates = [
		Path(filename),
		Path(__file__).resolve().parent / filename,
		Path(__file__).resolve().parent.parent / filename,
	]
	for candidate in candidates:
		if candidate.exists():
			return str(candidate)
	raise FileNotFoundError(f"Could not find {filename}. Tried: " + ", ".join(str(p) for p in candidates))


def ensure_dir(path: str) -> None:
	if not os.path.exists(path):
		os.makedirs(path, exist_ok=True)


def fill_missing_values(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
	"""Replicates task-specific imputations to ensure features are built on clean data."""
	train = train_df.copy()
	test = test_df.copy()

	# Age by Pclass (medians from train)
	if "Age" in train.columns and "Pclass" in train.columns:
		age_median_by_pclass = train.groupby("Pclass")["Age"].median()
		train["Age"] = train["Age"].fillna(train.groupby("Pclass")["Age"].transform("median"))
		global_age_median = float(train_df["Age"].median())
		test_age_fill = test.get("Pclass").map(age_median_by_pclass) if "Pclass" in test.columns else None
		if test_age_fill is not None:
			test["Age"] = test["Age"].fillna(test_age_fill)
			test["Age"] = test["Age"].fillna(global_age_median)

	# Embarked mode from train
	if "Embarked" in train.columns and not train["Embarked"].mode().empty:
		embarked_mode: Final[str] = str(train["Embarked"].mode().iloc[0])
		train["Embarked"] = train["Embarked"].fillna(embarked_mode)
		if "Embarked" in test.columns:
			test["Embarked"] = test["Embarked"].fillna(embarked_mode)

	# Fare median from train
	if "Fare" in train.columns:
		fare_median = float(train["Fare"].median())
		train["Fare"] = train["Fare"].fillna(fare_median)
		if "Fare" in test.columns:
			test["Fare"] = test["Fare"].fillna(fare_median)

	return train, test


TITLE_REGEX: Final[re.Pattern[str]] = re.compile(r",\s*([^\.]+)\.")


def extract_title(name: str) -> str:
	if not isinstance(name, str):
		return "Unknown"
	m = TITLE_REGEX.search(name)
	if not m:
		return "Unknown"
	return m.group(1).strip()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	# FamilySize and IsAlone
	df["FamilySize"] = df.get("SibSp", 0).fillna(0) + df.get("Parch", 0).fillna(0) + 1
	df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
	# Title from Name
	if "Name" in df.columns:
		df["Title"] = df["Name"].map(extract_title)
	else:
		df["Title"] = "Unknown"
	return df


def main() -> None:
	pd.set_option("display.width", 200)
	pd.set_option("display.max_columns", None)

	train_path: Final[str] = resolve_dataset_path("train.csv")
	test_path: Final[str] = resolve_dataset_path("test.csv")
	out_dir: Final[str] = os.path.join("titanic", "processed")
	ensure_dir(out_dir)

	train_df = pd.read_csv(train_path)
	test_df = pd.read_csv(test_path)

	# Impute as per earlier step (idempotent if уже заполнено)
	train_filled, test_filled = fill_missing_values(train_df, test_df)

	# Add features
	train_feat = add_features(train_filled)
	test_feat = add_features(test_filled)

	# Quick sanity prints
	print("New feature samples (train):")
	print(train_feat[[c for c in ["PassengerId", "FamilySize", "IsAlone", "Title"] if c in train_feat.columns]].head())
	print("\nTitle counts (train):")
	print(train_feat["Title"].value_counts().head(20))

	# Save
	train_out = os.path.join(out_dir, "train_features.csv")
	test_out = os.path.join(out_dir, "test_features.csv")
	train_feat.to_csv(train_out, index=False)
	test_feat.to_csv(test_out, index=False)
	print(f"\nSaved: {train_out}")
	print(f"Saved: {test_out}")


if __name__ == "__main__":
	main()


