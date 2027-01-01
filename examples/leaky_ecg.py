"""A realistic ICU ECG alarm pipeline — with a causality leak.

The alarm fires at t=300s. Features must come from t<=300s only.
Run:  futurecut scan examples/leaky_ecg.py
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def extract_features(signal_360s, fs=250):
    sos = butter(4, [0.5, 40], btype="bandpass", fs=fs, output="sos")
    cleaned = sosfiltfilt(sos, signal_360s)          # non-causal filter...
    pre_alarm = cleaned[int(270 * fs):int(300 * fs)]  # ...window cut AFTER
    return np.array([pre_alarm.mean(), pre_alarm.std(), np.abs(pre_alarm).max()])


def main(X, y, patient_id):
    X = SimpleImputer(strategy="median").fit_transform(X)
    X = StandardScaler().fit_transform(X)
    X, y = SMOTE(random_state=42).fit_resample(X, y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model.score(X_test, y_test)
