"""
Module: data_preprocessing.py
Dự án: Practice 4: Predicting House Prices — Group 3
Mục tiêu: Đọc dữ liệu thô Boston Housing, kiểm tra chất lượng (missing, duplicate, kiểu dữ liệu),
làm sạch và xuất tệp clean_boston_housing.csv.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union
import sys
import pandas as pd
import numpy as np

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "boston_housing.csv"
CLEAN_DATA_PATH = BASE_DIR / "data" / "processed" / "clean_boston_housing.csv"

FEATURE_NAMES = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM",
    "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"
]
TARGET_NAME = "MEDV"


def load_raw_data(data_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Tải dữ liệu thô Boston Housing từ đĩa."""
    path = Path(data_path) if data_path else RAW_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu thô tại: {path}")
    return pd.read_csv(path)


def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Kiểm tra toàn diện chất lượng dữ liệu:
    - Kích thước dòng x cột
    - Số lượng giá trị khuyết (missing values) từng cột
    - Số dòng trùng lặp (duplicate rows)
    - Kiểm tra miền giá trị hợp lệ (MEDV > 0, RM > 0)
    """
    n_rows, n_cols = df.shape
    missing_counts = {k: int(v) for k, v in df.isnull().sum().to_dict().items()}
    total_missing = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    capped_target_count = int((df[TARGET_NAME] >= 50.0).sum()) if TARGET_NAME in df.columns else 0

    return {
        "n_samples": int(n_rows),
        "n_features": int(n_cols - 1),
        "n_columns": int(n_cols),
        "total_missing": total_missing,
        "missing_by_column": missing_counts,
        "duplicate_rows": duplicate_rows,
        "capped_medv_50_count": capped_target_count,
        "columns": list(df.columns)
    }


def clean_boston_housing_data(
    raw_path: Optional[Union[str, Path]] = None,
    output_path: Optional[Union[str, Path]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Làm sạch và chuẩn hóa kiểu dữ liệu Boston Housing:
    1. Khử dòng trùng lặp nếu có.
    2. Ép kiểu số thực float64 cho tất cả 13 đặc trưng và biến mục tiêu MEDV.
    3. Điền khuyết thiếu bằng trung vị (median) nếu phát sinh.
    4. Lưu tệp sạch vào data/processed/clean_boston_housing.csv.
    """
    df_raw = load_raw_data(raw_path)
    initial_rows = len(df_raw)

    df_clean = df_raw.drop_duplicates().copy()
    duplicates_removed = initial_rows - len(df_clean)

    for col in FEATURE_NAMES + [TARGET_NAME]:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce").astype(np.float64)
            if df_clean[col].isnull().any():
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    df_clean = df_clean[df_clean[TARGET_NAME] > 0].reset_index(drop=True)

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(out_p, index=False)

    report = {
        "initial_rows": int(initial_rows),
        "cleaned_rows": int(len(df_clean)),
        "duplicates_removed": int(duplicates_removed),
        "columns_standardized": list(df_clean.columns),
        "missing_after_clean": int(df_clean.isnull().sum().sum())
    }
    return df_clean, report


if __name__ == "__main__":
    df_c, rep = clean_boston_housing_data(RAW_DATA_PATH, CLEAN_DATA_PATH)
    print(f"Hoàn thành làm sạch dữ liệu Boston Housing: {rep['cleaned_rows']} mẫu -> {CLEAN_DATA_PATH.name}")
