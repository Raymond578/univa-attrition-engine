from __future__ import annotations

import pandas as pd


def build_schema_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a compact schema table:
      - dtype
      - number of unique values
      - number of missing values
      - example value (first non-null, as string).
    """
    dtypes = df.dtypes.astype(str)
    n_unique = df.nunique()
    n_missing = df.isna().sum()

    example_values = df.apply(
        lambda col: col.dropna().iloc[0] if col.dropna().shape[0] > 0 else None
    ).astype(str)

    schema_df = pd.DataFrame(
        {
            "dtype": dtypes,
            "n_unique": n_unique,
            "n_missing": n_missing,
            "example_value": example_values,
        }
    )

    # Keep columns in original order
    schema_df = schema_df.loc[df.columns]

    return schema_df


def build_numeric_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a transposed describe() for numeric columns.
    """
    num_cols = df.select_dtypes(include=["number"]).columns
    stats_df = df[num_cols].describe().T
    return stats_df
