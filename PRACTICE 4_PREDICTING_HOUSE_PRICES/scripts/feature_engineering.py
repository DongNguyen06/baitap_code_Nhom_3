"""
Module: feature_engineering.py
Dự án: Practice 4: Predicting House Prices — Nhóm 3
Mục tiêu: Làm sạch (lọc 16 mẫu chặn trần MEDV = 50.0, bỏ cột RAD, đổi tên tiếng Anh dễ đọc),
chia tách Train/Test 80/20 độc lập và khớp StandardScaler chỉ trên Train để chống rò rỉ dữ liệu.
"""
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
    RAW_DATA_PATH,
    PROCESSED_DIR,
    CLEAN_CSV,
    TRAIN_CSV,
    TEST_CSV,
    TRAIN_TEST_JOBLIB,
    PREPROCESSOR_JOBLIB,
    RAW_FEATURE_NAMES,
    RAW_TARGET_NAME,
    DROPPED_RAW_FEATURES,
    COLUMN_RENAME_MAP,
    RAW_COLUMN_VI_MAP,
    FEATURE_NAMES,
    TARGET_NAME,
    FEATURE_VI_MAP,
    RANDOM_STATE,
    TEST_SIZE,
)
from data.scripts.data_preprocessing import clean_boston_housing_data


def load_raw_data() -> pd.DataFrame:
    """Nạp tập dữ liệu Boston Housing từ tệp CSV gốc."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {RAW_DATA_PATH}")
    return pd.read_csv(RAW_DATA_PATH)


def build_column_mapping_table() -> list:
    """Tạo bảng quy đổi tên cột gốc -> tiếng Anh mới kèm chú thích tiếng Việt cho báo cáo FE."""
    rows = []
    for raw_col in RAW_FEATURE_NAMES:
        if raw_col in DROPPED_RAW_FEATURES:
            continue
        new_col = COLUMN_RENAME_MAP[raw_col]
        rows.append({
            "raw_col": raw_col,
            "new_col": new_col,
            "role": "Đặc trưng đầu vào",
            "vi_meaning": RAW_COLUMN_VI_MAP.get(raw_col, ""),
        })
    rows.append({
        "raw_col": RAW_TARGET_NAME,
        "new_col": TARGET_NAME,
        "role": "Biến mục tiêu (y)",
        "vi_meaning": RAW_COLUMN_VI_MAP.get(RAW_TARGET_NAME, ""),
    })
    return rows


def split_and_scale_data(
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save_clean: bool = False,
):
    """
    Làm sạch (490 mẫu x 12 đặc trưng tiếng Anh mới), chia Train/Test (80/20)
    và khớp StandardScaler chỉ trên tập Train.
    """
    df_clean, _ = clean_boston_housing_data(RAW_DATA_PATH, CLEAN_CSV if save_clean else None)
    X = df_clean[FEATURE_NAMES].values
    y = df_clean[TARGET_NAME].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def save_processed_arrays() -> dict:
    """
    Thực thi trọn gói Chặng 2 và lưu hiện vật bàn giao sang Chặng 3 & 4 (không ghi trùng scaler.joblib):
    - data/processed/clean_boston_housing.csv (490 dòng x 13 cột tiếng Anh mới)
    - data/processed/train.csv, test.csv
    - data/processed/train_test_data.joblib (gồm cả X_train_raw & X_train đã chuẩn hóa)
    - data/processed/X_train_scaled.npy, X_test_scaled.npy, y_train.npy, y_test.npy
    - models/saved_models/preprocessor.joblib
    """
    df_clean, clean_report = clean_boston_housing_data(RAW_DATA_PATH, CLEAN_CSV)
    X = df_clean[FEATURE_NAMES].values
    y = df_clean[TARGET_NAME].values

    indices = np.arange(len(df_clean))
    train_idx, test_idx = train_test_split(
        indices, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    overlap_count = int(len(set(train_idx.tolist()) & set(test_idx.tolist())))

    X_train_raw, X_test_raw = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    train_df = pd.DataFrame(X_train_raw, columns=FEATURE_NAMES)
    train_df[TARGET_NAME] = y_train
    train_df.to_csv(TRAIN_CSV, index=False)

    test_df = pd.DataFrame(X_test_raw, columns=FEATURE_NAMES)
    test_df[TARGET_NAME] = y_test
    test_df.to_csv(TEST_CSV, index=False)

    # Khớp StandardScaler duy nhất trên tập Train để chống rò rỉ dữ liệu
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    np.save(PROCESSED_DIR / "X_train_scaled.npy", X_train_scaled)
    np.save(PROCESSED_DIR / "X_test_scaled.npy", X_test_scaled)
    np.save(PROCESSED_DIR / "y_train.npy", y_train)
    np.save(PROCESSED_DIR / "y_test.npy", y_test)

    joblib.dump(scaler, PREPROCESSOR_JOBLIB)
    joblib.dump(
        {
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "X_train_raw": X_train_raw,
            "X_test_raw": X_test_raw,
            "y_train": y_train,
            "y_test": y_test,
            "feature_names": FEATURE_NAMES,
            "target_name": TARGET_NAME,
            "feature_vi_map": FEATURE_VI_MAP,
            "column_rename_map": COLUMN_RENAME_MAP,
        },
        TRAIN_TEST_JOBLIB,
    )

    # Thống kê thực tế trước và sau chuẩn hóa cho từng đặc trưng trên cả Train & Test
    scaling_table = []
    for idx, col in enumerate(FEATURE_NAMES):
        scaling_table.append({
            "feature": col,
            "vi_meaning": FEATURE_VI_MAP.get(col, ""),
            "raw_mean_train": round(float(scaler.mean_[idx]), 4),
            "raw_std_train": round(float(scaler.scale_[idx]), 4),
            "scaled_mean_train": round(float(X_train_scaled[:, idx].mean()), 4),
            "scaled_std_train": round(float(X_train_scaled[:, idx].std()), 4),
            "scaled_mean_test": round(float(X_test_scaled[:, idx].mean()), 4),
            "scaled_std_test": round(float(X_test_scaled[:, idx].std()), 4),
        })

    return {
        "initial_rows": clean_report["initial_rows"],
        "duplicates_removed": clean_report["duplicates_removed"],
        "capped_removed": clean_report["capped_removed"],
        "cleaned_rows": clean_report["cleaned_rows"],
        "dropped_columns": clean_report["dropped_columns"],
        "cleaning_steps": clean_report["cleaning_steps"],
        "train_samples": int(len(X_train_scaled)),
        "test_samples": int(len(X_test_scaled)),
        "overlap_count": overlap_count,
        "features": int(len(FEATURE_NAMES)),
        "train_target_mean": round(float(y_train.mean()), 4),
        "test_target_mean": round(float(y_test.mean()), 4),
        "column_mapping_table": build_column_mapping_table(),
        "scaling_table": scaling_table,
        "feature_means_raw": {col: round(float(val), 4) for col, val in zip(FEATURE_NAMES, scaler.mean_)},
        "feature_stds_raw": {col: round(float(val), 4) for col, val in zip(FEATURE_NAMES, scaler.scale_)},
    }


if __name__ == "__main__":
    meta = save_processed_arrays()
    print(f"Đã lưu dữ liệu tiền xử lý: {meta['train_samples']} Train, {meta['test_samples']} Test ({meta['features']} đặc trưng)")
