import sys
from typing import Final

import pandas as pd


def compute_missing_values(dataframe: pd.DataFrame) -> pd.DataFrame:
	"""Return missing values summary sorted by count (desc)."""
	missing_count = dataframe.isna().sum()
	missing_percent = (missing_count / len(dataframe)) * 100
	missing_summary = (
		pd.DataFrame({
			"missing_count": missing_count,
			"missing_percent": missing_percent.round(2),
		})
		.loc[lambda df: df["missing_count"] > 0]
		.sort_values(by=["missing_count", "missing_percent"], ascending=False)
	)
	return missing_summary


def summarize_dataframe(dataframe: pd.DataFrame, dataset_name: str) -> None:
	print("=" * 80)
	print(f"Dataset: {dataset_name}")
	print("-" * 80)
	print(f"Shape: {dataframe.shape}")
	print("\nDtypes:")
	print(dataframe.dtypes)
	print("\nHead (5):")
	print(dataframe.head(5))

	print("\nMissing values (all columns):")
	missing_all = compute_missing_values(dataframe)
	print(missing_all if not missing_all.empty else "No missing values")

	features_of_interest: Final[list[str]] = [
		"Name",
		"Sex",
		"Age",
		"Pclass",
		"SibSp",
		"Parch",
		"Fare",
		"Embarked",
	]
	available_features = [c for c in features_of_interest if c in dataframe.columns]
	if available_features:
		print("\nMissing values (selected features):")
		print(compute_missing_values(dataframe[available_features]))


def main() -> None:
	train_path: Final[str] = "train.csv"
	test_path: Final[str] = "test.csv"

	# Display options for readability
	pd.set_option("display.max_columns", None)
	pd.set_option("display.width", 120)

	try:
		train_df = pd.read_csv(train_path)
		test_df = pd.read_csv(test_path)
	except FileNotFoundError as exc:
		print(f"File not found: {exc}")
		sys.exit(1)

	summarize_dataframe(train_df, "train.csv")
	summarize_dataframe(test_df, "test.csv")


if __name__ == "__main__":
	main()


