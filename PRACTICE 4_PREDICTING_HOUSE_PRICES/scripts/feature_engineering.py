from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import (
    RAW_DATA_PATH, PROCESSED_DIR, CLEAN_CSV, TRAIN_CSV, TEST_CSV,
    TRAIN_TEST_JOBLIB, PREPROCESSOR_JOBLIB,
    FEATURE_NAMES, TARGET_NAME, RANDOM_STATE, TEST_SIZE
)
from data.scripts.data_preprocessing import clean_boston_housing_data


def load_raw_data() -> pd.DataFrame:
    """Nạp tập dữ liệu Boston Housing từ tệp CSV offline."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {RAW_DATA_PATH}")
    return pd.read_csv(RAW_DATA_PATH)


def split_and_scale_data(test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """
    Làm sạch, tách dữ liệu train/test (80/20) và chuẩn hóa đặc trưng bằng StandardScaler.
    Chỉ fit_transform trên tập Train và transform trên tập Test để chống rò rỉ dữ liệu.
    """
    df_clean, _ = clean_boston_housing_data(RAW_DATA_PATH, CLEAN_CSV)
    X = df_clean[FEATURE_NAMES].values
    y = df_clean[TARGET_NAME].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def save_processed_arrays():
    """
    Lưu toàn bộ hiện vật tiền xử lý đồng bộ Practice 1, 2, 3:
    - data/processed/clean_boston_housing.csv
    - data/processed/train.csv, test.csv
    - data/processed/train_test_data.joblib
    - data/processed/X_train_scaled.npy, X_test_scaled.npy, y_train.npy, y_test.npy, scaler.joblib
    - models/saved_models/preprocessor.joblib
    """
    df_clean, clean_report = clean_boston_housing_data(RAW_DATA_PATH, CLEAN_CSV)
    X = df_clean[FEATURE_NAMES].values
    y = df_clean[TARGET_NAME].values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    train_df = pd.DataFrame(X_train_raw, columns=FEATURE_NAMES)
    train_df[TARGET_NAME] = y_train
    train_df.to_csv(TRAIN_CSV, index=False)

    test_df = pd.DataFrame(X_test_raw, columns=FEATURE_NAMES)
    test_df[TARGET_NAME] = y_test
    test_df.to_csv(TEST_CSV, index=False)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # Lưu mảng .npy & scaler.joblib trong data/processed/
    np.save(PROCESSED_DIR / "X_train_scaled.npy", X_train_scaled)
    np.save(PROCESSED_DIR / "X_test_scaled.npy", X_test_scaled)
    np.save(PROCESSED_DIR / "y_train.npy", y_train)
    np.save(PROCESSED_DIR / "y_test.npy", y_test)
    joblib.dump(scaler, PROCESSED_DIR / "scaler.joblib")

    # Lưu preprocessor.joblib và train_test_data.joblib theo chuẩn Practice 1, 2, 3
    joblib.dump(scaler, PREPROCESSOR_JOBLIB)
    joblib.dump({
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": FEATURE_NAMES,
        "target_name": TARGET_NAME
    }, TRAIN_TEST_JOBLIB)

    return {
        "initial_rows": clean_report["initial_rows"],
        "cleaned_rows": clean_report["cleaned_rows"],
        "duplicates_removed": clean_report["duplicates_removed"],
        "train_samples": int(len(X_train_scaled)),
        "test_samples": int(len(X_test_scaled)),
        "features": int(len(FEATURE_NAMES)),
        "feature_means_raw": {col: round(float(val), 4) for col, val in zip(FEATURE_NAMES, scaler.mean_)},
        "feature_stds_raw": {col: round(float(val), 4) for col, val in zip(FEATURE_NAMES, scaler.scale_)}
    }


if __name__ == "__main__":
    meta = save_processed_arrays()
    print(f"Đã lưu dữ liệu tiền xử lý: {meta['train_samples']} mẫu Train, {meta['test_samples']} mẫu Test")
