"""Tabular leaks: target encoding and augmentation before the split."""
from sklearn.model_selection import train_test_split


def main(df):
    # FC014: encoding uses every label, including held-out rows.
    df["city_enc"] = df.groupby("city")["label"].transform("mean")
    X_aug = augment_rows(df)  # FC013: augmented copies straddle the split
    return train_test_split(X_aug, df["label"], test_size=0.2)
