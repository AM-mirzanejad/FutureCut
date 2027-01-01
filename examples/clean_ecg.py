"""The same pipeline, leak-free. FutureCut must stay silent here."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


def extract_features(signal_360s, fs=250):
    pre_alarm_raw = signal_360s[int(270 * fs):int(300 * fs)]  # cut FIRST
    sos = butter(4, [0.5, 40], btype="bandpass", fs=fs, output="sos")
    cleaned = sosfiltfilt(sos, pre_alarm_raw)  # filter only what we may see
    return np.array([cleaned.mean(), cleaned.std(), np.abs(cleaned).max()])


def main(X, y, patient_id):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=patient_id))
    pipe = ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=42)),
        ("model", RandomForestClassifier(random_state=42)),
    ])
    pipe.fit(X[train_idx], y[train_idx])
    return pipe.score(X[test_idx], y[test_idx])
