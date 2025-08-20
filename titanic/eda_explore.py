import os
from pathlib import Path
from typing import Final

import pandas as pd

try:
	import matplotlib.pyplot as plt
	import seaborn as sns
	HAS_PLOTTING: Final[bool] = True
except Exception:
	HAS_PLOTTING = False


def ensure_dir(path: str) -> None:
	if not os.path.exists(path):
		os.makedirs(path, exist_ok=True)


def analyze_survival_distribution(train_df: pd.DataFrame, outdir: str) -> None:
	print("=" * 80)
	print("Целевая переменная: Survived")
	print("-" * 80)
	counts = train_df["Survived"].value_counts().sort_index()
	rates = train_df["Survived"].value_counts(normalize=True).sort_index() * 100
	print("Counts:")
	print(counts)
	print("Rates (%):")
	print(rates.round(2))

	if HAS_PLOTTING:
		fig, axes = plt.subplots(1, 2, figsize=(10, 4))
		sns.barplot(x=counts.index, y=counts.values, ax=axes[0])
		axes[0].set_title("Survived counts")
		axes[0].set_xlabel("Survived")
		axes[0].set_ylabel("Count")

		sns.barplot(x=rates.index, y=rates.values, ax=axes[1])
		axes[1].set_title("Survived rates (%)")
		axes[1].set_xlabel("Survived")
		axes[1].set_ylabel("Rate (%)")

		plt.tight_layout()
		ensure_dir(outdir)
		fig.savefig(os.path.join(outdir, "survived_distribution.png"), dpi=150)
		plt.close(fig)


def analyze_categorical_influence(train_df: pd.DataFrame, outdir: str) -> None:
	print("=" * 80)
	print("Влияние категориальных признаков на выживаемость")
	print("-" * 80)
	categorical_features: Final[list[str]] = ["Sex", "Pclass", "Embarked"]
	for feature in categorical_features:
		if feature not in train_df.columns:
			continue
		group = (
			train_df.groupby(feature)["Survived"].agg(["mean", "count"]).rename(columns={"mean": "survival_rate", "count": "count"})
		)
		group["survival_rate"] = (group["survival_rate"] * 100).round(2)
		group_sorted = group.sort_values("survival_rate", ascending=False)
		print(f"\nFeature: {feature}")
		print(group_sorted.to_string())
		# Save CSV summary
		ensure_dir(outdir)
		group_sorted.to_csv(os.path.join(outdir, f"survival_by_{feature}.csv"))

		if HAS_PLOTTING:
			fig, ax = plt.subplots(figsize=(5, 4))
			sns.barplot(x=group.index.astype(str), y=group["survival_rate"], ax=ax)
			ax.set_title(f"Survival rate by {feature} (%)")
			ax.set_xlabel(feature)
			ax.set_ylabel("Survival rate (%)")
			plt.tight_layout()
			ensure_dir(outdir)
			fig.savefig(os.path.join(outdir, f"survival_by_{feature}.png"), dpi=150)
			plt.close(fig)


def correlation_matrix(train_df: pd.DataFrame, outdir: str) -> None:
	print("=" * 80)
	print("Корреляции числовых признаков")
	print("-" * 80)
	numeric_cols = [c for c in ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"] if c in train_df.columns]
	corr = train_df[numeric_cols].corr(numeric_only=True)
	print(corr.round(3).to_string())
	# Save CSV matrix
	ensure_dir(outdir)
	corr.to_csv(os.path.join(outdir, "correlation_matrix.csv"))

	if HAS_PLOTTING:
		fig, ax = plt.subplots(figsize=(6, 5))
		sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, square=True, ax=ax)
		ax.set_title("Correlation matrix")
		plt.tight_layout()
		ensure_dir(outdir)
		fig.savefig(os.path.join(outdir, "correlation_matrix.png"), dpi=150)
		plt.close(fig)


def _summarize_age_by_groups(train_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
	group_sizes = train_df.groupby(group_cols).size().rename("n_rows")
	age_stats = (
		train_df.groupby(group_cols)["Age"].agg(
			age_non_null="count",
			age_mean="mean",
			age_median="median",
			age_std="std",
			age_min="min",
			age_q25=lambda s: s.quantile(0.25),
			age_q75=lambda s: s.quantile(0.75),
			age_max="max",
		)
	)
	result = age_stats.join(group_sizes, how="left")
	result["age_missing"] = result["n_rows"] - result["age_non_null"]
	result["age_missing_percent"] = (result["age_missing"] / result["n_rows"] * 100).round(2)
	return result


def analyze_age_distributions(train_df: pd.DataFrame, outdir: str) -> None:
	print("=" * 80)
	print("Распределение возраста (Age) по классам и выживаемости")
	print("-" * 80)

	for groups, name in [
		(["Pclass"], "age_by_Pclass"),
		(["Survived"], "age_by_Survived"),
		(["Pclass", "Survived"], "age_by_Pclass_Survived"),
	]:
		if not all(col in train_df.columns for col in groups):
			continue
		summary = _summarize_age_by_groups(train_df, groups).round(2)
		print(f"\nSummary: {name}")
		print(summary.to_string())
		ensure_dir(outdir)
		summary.to_csv(os.path.join(outdir, f"{name}.csv"))

	if HAS_PLOTTING:
		# Boxplots
		if "Pclass" in train_df.columns:
			fig, ax = plt.subplots(figsize=(6, 4))
			sns.boxplot(data=train_df, x="Pclass", y="Age", ax=ax)
			ax.set_title("Age distribution by Pclass")
			plt.tight_layout()
			ensure_dir(outdir)
			fig.savefig(os.path.join(outdir, "age_box_by_Pclass.png"), dpi=150)
			plt.close(fig)
		if all(c in train_df.columns for c in ["Survived", "Pclass"]):
			fig, ax = plt.subplots(figsize=(7, 4))
			sns.boxplot(data=train_df, x="Pclass", y="Age", hue="Survived", ax=ax)
			ax.set_title("Age by Pclass and Survived")
			plt.tight_layout()
			ensure_dir(outdir)
			fig.savefig(os.path.join(outdir, "age_box_by_Pclass_Survived.png"), dpi=150)
			plt.close(fig)


def analyze_fare_vs_survival(train_df: pd.DataFrame, outdir: str) -> None:
	print("=" * 80)
	print("Связь Fare с выживаемостью")
	print("-" * 80)
	if "Fare" not in train_df.columns:
		print("Fare column not found.")
		return

	# Fare summary by Survived
	fare_summary = (
		train_df.groupby("Survived")["Fare"].agg(
			count="count",
			mean="mean",
			median="median",
			std="std",
			min="min",
			q25=lambda s: s.quantile(0.25),
			q75=lambda s: s.quantile(0.75),
			max="max",
		)
		.round(2)
	)
	print("Fare summary by Survived:")
	print(fare_summary.to_string())
	ensure_dir(outdir)
	fare_summary.to_csv(os.path.join(outdir, "fare_summary_by_survived.csv"))

	# Survival rate by Fare quantiles
	fare_filled = train_df["Fare"].fillna(train_df["Fare"].median())
	try:
		fare_quintiles = pd.qcut(fare_filled, q=5, labels=["Q1","Q2","Q3","Q4","Q5"], duplicates="drop")
	except ValueError:
		# Fallback to 4 quantiles if not enough unique values
		fare_quintiles = pd.qcut(fare_filled, q=4, labels=["Q1","Q2","Q3","Q4"], duplicates="drop")
	train_df = train_df.copy()
	train_df["FareQuantile"] = fare_quintiles
	quantile_group = (
		train_df.groupby("FareQuantile")["Survived"].agg(["mean", "count"]).rename(columns={"mean": "survival_rate", "count": "count"})
	)
	quantile_group["survival_rate"] = (quantile_group["survival_rate"] * 100).round(2)
	print("\nSurvival rate by Fare quantiles:")
	print(quantile_group.to_string())
	quantile_group.to_csv(os.path.join(outdir, "survival_by_fare_quantile.csv"))

	if HAS_PLOTTING:
		fig, ax = plt.subplots(figsize=(6, 4))
		sns.barplot(x=quantile_group.index.astype(str), y=quantile_group["survival_rate"], ax=ax)
		ax.set_title("Survival rate by Fare quantiles (%)")
		ax.set_xlabel("Fare quantile")
		ax.set_ylabel("Survival rate (%)")
		plt.tight_layout()
		ensure_dir(outdir)
		fig.savefig(os.path.join(outdir, "survival_by_fare_quantile.png"), dpi=150)
		plt.close(fig)


def analyze_family_relations(train_df: pd.DataFrame, outdir: str) -> None:
	print("=" * 80)
	print("Семейные связи: FamilySize и одиночки (isAlone)")
	print("-" * 80)
	if not all(c in train_df.columns for c in ["SibSp", "Parch"]):
		print("SibSp/Parch columns not found.")
		return

	df = train_df.copy()
	df["FamilySize"] = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1
	df["isAlone"] = (df["FamilySize"] == 1).astype(int)

	# Survival by FamilySize
	family_group = df.groupby("FamilySize")["Survived"].agg(["mean", "count"]).rename(columns={"mean": "survival_rate", "count": "count"})
	family_group["survival_rate"] = (family_group["survival_rate"] * 100).round(2)
	print("Survival rate by FamilySize:")
	print(family_group.to_string())
	ensure_dir(outdir)
	family_group.to_csv(os.path.join(outdir, "survival_by_family_size.csv"))

	# Survival by isAlone
	alone_group = df.groupby("isAlone")["Survived"].agg(["mean", "count"]).rename(columns={"mean": "survival_rate", "count": "count"})
	alone_group["survival_rate"] = (alone_group["survival_rate"] * 100).round(2)
	print("\nSurvival rate by isAlone (1=alone):")
	print(alone_group.to_string())
	alone_group.to_csv(os.path.join(outdir, "survival_by_isAlone.csv"))

	if HAS_PLOTTING:
		fig, ax = plt.subplots(figsize=(6, 4))
		sns.lineplot(x=family_group.index, y=family_group["survival_rate"], marker="o", ax=ax)
		ax.set_title("Survival rate vs FamilySize")
		ax.set_xlabel("FamilySize")
		ax.set_ylabel("Survival rate (%)")
		plt.tight_layout()
		ensure_dir(outdir)
		fig.savefig(os.path.join(outdir, "survival_vs_family_size.png"), dpi=150)
		plt.close(fig)


def main() -> None:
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

	train_path: Final[str] = resolve_dataset_path("train.csv")
	outdir: Final[str] = os.path.join("titanic", "figures")

	pd.set_option("display.max_columns", None)
	pd.set_option("display.width", 240)
	pd.set_option("display.max_colwidth", None)

	train_df = pd.read_csv(train_path)

	analyze_survival_distribution(train_df, outdir)
	analyze_categorical_influence(train_df, outdir)
	correlation_matrix(train_df, outdir)
	analyze_age_distributions(train_df, outdir)
	analyze_fare_vs_survival(train_df, outdir)
	analyze_family_relations(train_df, outdir)


if __name__ == "__main__":
	main()


