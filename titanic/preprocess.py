import os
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


def summarize_missing(df: pd.DataFrame, name: str) -> None:
	cols = [c for c in ["Age", "Embarked", "Fare"] if c in df.columns]
	print(f"Missing summary for {name}:")
	if cols:
		print(df[cols].isna().sum())
	else:
		print("No target columns found.")


def fill_missing_values(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
	train = train_df.copy()
	test = test_df.copy()

	# 1) Age: fill by median per Pclass (medians computed on train)
	if "Age" in train.columns and "Pclass" in train.columns:
		age_median_by_pclass = train.groupby("Pclass")["Age"].median()
		# Train: use group-wise median via transform to avoid alignment issues
		train["Age"] = train["Age"].fillna(train.groupby("Pclass")["Age"].transform("median"))
		# Test: map Pclass to train medians; fallback to global train median
		global_age_median = float(train_df["Age"].median())
		test_age_fill = test["Pclass"].map(age_median_by_pclass)
		test["Age"] = test["Age"].fillna(test_age_fill)
		test["Age"] = test["Age"].fillna(global_age_median)

	# 2) Embarked: fill with mode (most frequent) from train
	if "Embarked" in train.columns:
		if not train["Embarked"].mode().empty:
			embarked_mode: Final[str] = str(train["Embarked"].mode().iloc[0])
			train["Embarked"] = train["Embarked"].fillna(embarked_mode)
			if "Embarked" in test.columns:
				test["Embarked"] = test["Embarked"].fillna(embarked_mode)

	# 3) Fare: fill with train median
	if "Fare" in train.columns:
		fare_median = float(train["Fare"].median())
		train["Fare"] = train["Fare"].fillna(fare_median)
		if "Fare" in test.columns:
			test["Fare"] = test["Fare"].fillna(fare_median)

	return train, test


def main() -> None:
	pd.set_option("display.width", 200)
	pd.set_option("display.max_columns", None)

	train_path: Final[str] = resolve_dataset_path("train.csv")
	test_path: Final[str] = resolve_dataset_path("test.csv")
	out_dir: Final[str] = os.path.join("titanic", "processed")
	ensure_dir(out_dir)

	train_df = pd.read_csv(train_path)
	test_df = pd.read_csv(test_path)

	print("Before fill:")
	summarize_missing(train_df, "train")
	summarize_missing(test_df, "test")

	train_filled, test_filled = fill_missing_values(train_df, test_df)

	print("\nAfter fill:")
	summarize_missing(train_filled, "train")
	summarize_missing(test_filled, "test")

	train_out = os.path.join(out_dir, "train_processed.csv")
	test_out = os.path.join(out_dir, "test_processed.csv")
	train_filled.to_csv(train_out, index=False)
	test_filled.to_csv(test_out, index=False)
	print(f"\nSaved: {train_out}")
	print(f"Saved: {test_out}")


if __name__ == "__main__":
	main()


