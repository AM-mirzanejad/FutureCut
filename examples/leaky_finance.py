"""Time-series features that read the future (FC002, FC010)."""
import pandas as pd
from sklearn.model_selection import train_test_split


def features(df: pd.DataFrame) -> pd.DataFrame:
    df["next_close"] = df["close"].shift(-1)            # tomorrow's price
    df["smooth"] = df["close"].rolling(7, center=True).mean()
    df["filled"] = df["volume"].bfill()
    return df


def main(df):
    X = features(df)
    df = df.sort_values("timestamp")
    # Shuffled split on time-stamped rows: the future trains the past.
    return train_test_split(X, df["label"], test_size=0.2, random_state=42)
