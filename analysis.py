"""Exploratory data analysis of the Seaborn Titanic dataset.

Run with: python analysis.py
The first run may need an internet connection so Seaborn can download the data.
"""

import pandas as pd
import seaborn as sns


def main() -> None:
    # Questions to guide this analysis:
    # 1. Did women survive at a higher rate than men?
    # 2. How did survival differ by passenger class?
    # 3. How did survival differ across age groups?
    df = sns.load_dataset("titanic")

    print("DATASET OVERVIEW")
    print("Shape:", df.shape)
    print("\nFirst five rows:\n", df.head())
    print("\nColumn types and non-null counts:")
    df.info()
    print("\nNumeric summary:\n", df.describe())

    print("\nMissing values before cleaning:\n", df.isna().sum())
    print("Duplicate rows before cleaning:", df.duplicated().sum())

    # Age is filled using passengers of the same class and sex, whose ages
    # are more comparable. Any remaining gaps use the overall median.
    df["age"] = df["age"].fillna(
        df.groupby(["pclass", "sex"], observed=True)["age"].transform("median")
    )
    df["age"] = df["age"].fillna(df["age"].median())

    # Deck is mostly missing, so it is removed. Embarked uses its most common
    # value, a simple choice for the few missing entries.
    df = df.drop(columns="deck")
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

    # Set useful data types for analysis.
    df["survived"] = df["survived"].astype("int64")
    df["pclass"] = df["pclass"].astype("category")
    for column in ("sex", "embarked", "who", "class", "embark_town", "alive"):
        if column in df:
            df[column] = df[column].astype("category")

    # Exact duplicate records are counted and reported. They are retained
    # because identical passenger records are not automatically errors.
    print("\nDuplicate rows after cleaning (retained):", df.duplicated().sum())
    print("Missing values after cleaning:\n", df.isna().sum())

    print("\nSURVIVAL RATE BY SEX")
    by_sex = df.groupby("sex", observed=True)["survived"].agg(["mean", "count"])
    print((by_sex.assign(mean=by_sex["mean"] * 100)).round(1).rename(columns={"mean": "survival_percent"}))

    print("\nSURVIVAL RATE BY PASSENGER CLASS")
    by_class = df.groupby("pclass", observed=True)["survived"].agg(["mean", "count"])
    print((by_class.assign(mean=by_class["mean"] * 100)).round(1).rename(columns={"mean": "survival_percent"}))

    df["age_band"] = pd.cut(
        df["age"], bins=[0, 12, 18, 40, 60, 100],
        labels=["Child", "Teen", "Adult", "Middle-aged", "Senior"],
        include_lowest=True,
    )
    by_age = df.groupby("age_band", observed=True)["survived"].agg(["mean", "count"])
    print("\nSURVIVAL RATE BY AGE BAND (percent):\n", (by_age.assign(mean=by_age["mean"] * 100)).round(1).rename(columns={"mean": "survival_percent"}))

    # Write concise, data-backed answers to the three guiding questions.
    women = by_sex.loc["female", "mean"] * 100
    men = by_sex.loc["male", "mean"] * 100
    class_rates = by_class["mean"] * 100
    age_rates = by_age["mean"].dropna() * 100
    print("\nTHREE FINDINGS")
    print(f"1. Women survived at {women:.1f}% compared with {men:.1f}% of men.")
    print(
        "2. Survival by class was "
        + ", ".join(f"class {int(c)}: {rate:.1f}%" for c, rate in class_rates.items())
        + "."
    )
    print(
        "3. Survival by age band was "
        + ", ".join(f"{band}: {rate:.1f}%" for band, rate in age_rates.items())
        + "."
    )
    print("These are observed associations in this dataset; they do not show that a factor caused survival.")


if __name__ == "__main__":
    main()
