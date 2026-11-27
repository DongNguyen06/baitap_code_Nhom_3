"""
Module: data_preprocessing.py
Dự án: Practice 4: Predicting House Prices — Nhóm 3
Mục tiêu: Đọc dữ liệu thô Boston Housing (Read-Only ở Chặng 1), lập bảng kiểm tra 14 cột,
và ở Chặng 2 thực hiện lọc 16 mẫu chặn trần MEDV = 50.0, loại cột đa cộng tuyến RAD,
đổi tên sang tiếng Anh dễ đọc và xuất clean_boston_housing.csv.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union
import sys
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import (
    RAW_DATA_PATH,
    CLEAN_CSV,
    RAW_FEATURE_NAMES,
    RAW_TARGET_NAME,
    DROPPED_RAW_FEATURES,
    COLUMN_RENAME_MAP,
    RAW_COLUMN_VI_MAP,
    FEATURE_NAMES,
    TARGET_NAME,
)

CLEAN_DATA_PATH = CLEAN_CSV

# Lý do ngắn gọn cho từng cột gốc trong bảng kiểm tra Chặng 1 (không nhắc tên mô hình)
_COLUMN_AUDIT_REASONS = {
    "CRIM": "Phản ánh an ninh khu vực; giữ lại và chuẩn hóa thang đo ở Chặng 2",
    "ZN": "Phản ánh tỷ lệ khu đất lô lớn / ngoại ô rộng; giữ lại",
    "INDUS": "Phản ánh tỷ lệ đất công nghiệp / phi bán lẻ; tương quan âm khá rõ với giá nhà",
    "CHAS": "Biến nhị phân vị trí ven sông Charles; giữ nguyên giá trị 0/1 và chuẩn hóa đồng bộ",
    "NOX": "Đo mức độ ô nhiễm không khí; tác động ngược chiều tới giá nhà",
    "RM": "Tương quan dương mạnh nhất với giá nhà (càng nhiều phòng giá càng cao)",
    "AGE": "Phản ánh tuổi đời khu dân cư (tỷ lệ nhà xây trước năm 1940)",
    "DIS": "Khoảng cách tới 5 trung tâm việc làm lớn tại Boston",
    "RAD": "Đa cộng tuyến rất mạnh với TAX (r = +0.91) nhưng gắn với giá nhà yếu hơn TAX -> loại bỏ",
    "TAX": "Thuế bất động sản; giữ lại đại diện cho nhóm thuế - hạ tầng thay cho RAD",
    "PTRATIO": "Tỷ lệ học sinh/giáo viên phản ánh chất lượng giáo dục khu vực; tương quan âm mạnh",
    "B": "Chỉ số nhân khẩu học trong bộ khảo sát gốc 1978; giữ lại theo dữ liệu bài tập",
    "LSTAT": "Tương quan âm mạnh nhất với giá nhà (% dân cư thu nhập thấp)",
    "MEDV": "Biến mục tiêu cần dự đoán ($1,000 USD); lọc 16 mẫu bị cắt trần ở mốc 50.0",
}


def load_raw_data(data_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Tải dữ liệu thô Boston Housing từ đĩa (chỉ đọc)."""
    path = Path(data_path) if data_path else RAW_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu thô tại: {path}")
    return pd.read_csv(path)


def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Kiểm tra toàn diện chất lượng dữ liệu gốc (Read-Only):
    - Kích thước dòng x cột, giá trị thiếu, dòng trùng lặp, số mẫu chặn trần MEDV >= 50.0.
    - Lập bảng kiểm tra từng cột (column_audit) gồm ý nghĩa tiếng Việt, quyết định Giữ/Loại và lý do.
    """
    n_rows, n_cols = df.shape
    missing_counts = {k: int(v) for k, v in df.isnull().sum().to_dict().items()}
    total_missing = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    capped_target_count = int((df[RAW_TARGET_NAME] >= 50.0).sum()) if RAW_TARGET_NAME in df.columns else 0

    column_audit = []
    for col in df.columns:
        if col == RAW_TARGET_NAME:
            decision = "Mục tiêu"
        elif col in DROPPED_RAW_FEATURES:
            decision = "Loại"
        else:
            decision = "Giữ"

        column_audit.append({
            "column": str(col),
            "new_name": COLUMN_RENAME_MAP.get(col, "—"),
            "vi_meaning": RAW_COLUMN_VI_MAP.get(col, ""),
            "missing_pct": round(float(df[col].isnull().mean() * 100.0), 2),
            "nunique": int(df[col].nunique()),
            "decision": decision,
            "reason": _COLUMN_AUDIT_REASONS.get(col, ""),
        })

    return {
        "n_samples": int(n_rows),
        "n_features": int(len(RAW_FEATURE_NAMES)),
        "n_columns": int(n_cols),
        "kept_features_count": int(len(FEATURE_NAMES)),
        "dropped_features_count": int(len(DROPPED_RAW_FEATURES)),
        "total_missing": total_missing,
        "missing_by_column": missing_counts,
        "duplicate_rows": duplicate_rows,
        "capped_medv_50_count": capped_target_count,
        "columns": list(df.columns),
        "column_audit": column_audit,
    }


def clean_boston_housing_data(
    raw_path: Optional[Union[str, Path]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Làm sạch và chuẩn hóa bảng dữ liệu Boston Housing cho Chặng 2:
    1. Khử dòng trùng lặp nếu có.
    2. Ép kiểu số thực float64 cho toàn bộ 14 cột gốc, loại dòng lỗi/trống (nếu phát sinh).
    3. Lọc bỏ các mẫu bị chặn trần giá MEDV >= 50.0 (16 mẫu bị cắt cụt ở biên phải).
    4. Loại cột đa cộng tuyến RAD (r = +0.91 với TAX) và đổi tên 12 đặc trưng + 1 mục tiêu sang tiếng Anh dễ đọc.
    5. Lưu tệp sạch vào data/processed/clean_boston_housing.csv (khi có output_path).
    """
    df_raw = load_raw_data(raw_path)
    initial_rows = len(df_raw)

    # 1. Xóa dòng trùng lặp
    df_work = df_raw.drop_duplicates().copy()
    duplicates_removed = initial_rows - len(df_work)

    # 2. Ép kiểu số thực float64 và loại dòng thiếu/không hợp lệ
    for col in RAW_FEATURE_NAMES + [RAW_TARGET_NAME]:
        if col in df_work.columns:
            df_work[col] = pd.to_numeric(df_work[col], errors="coerce").astype(np.float64)
    before_valid = len(df_work)
    df_work = df_work.dropna(subset=RAW_FEATURE_NAMES + [RAW_TARGET_NAME])
    df_work = df_work[df_work[RAW_TARGET_NAME] > 0]
    invalid_removed = before_valid - len(df_work)

    # 3. Lọc bỏ các khu phố có giá bị cắt trần ở mốc MEDV = 50.0 ($50k)
    before_cap = len(df_work)
    df_work = df_work[df_work[RAW_TARGET_NAME] < 50.0].reset_index(drop=True)
    capped_removed = before_cap - len(df_work)

    # 4. Bỏ cột đa cộng tuyến RAD và đổi tên 12 đặc trưng + biến mục tiêu sang tiếng Anh dễ hiểu
    df_clean = df_work.drop(columns=DROPPED_RAW_FEATURES, errors="ignore").rename(columns=COLUMN_RENAME_MAP)
    df_clean = df_clean[FEATURE_NAMES + [TARGET_NAME]].reset_index(drop=True)

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(out_p, index=False)

    cleaning_steps = [
        {
            "step": "Dữ liệu thô ban đầu",
            "rows_delta": int(initial_rows),
            "rows_after": int(initial_rows),
            "ratio_pct": 100.0,
            "note": "Tệp gốc boston_housing.csv (506 khu phố x 14 cột)",
        },
        {
            "step": "Loại dòng trùng lặp / lỗi kiểu số",
            "rows_delta": -int(duplicates_removed + invalid_removed),
            "rows_after": int(before_cap),
            "ratio_pct": round(before_cap / initial_rows * 100.0, 2),
            "note": "Dữ liệu gốc không có dòng trùng lặp hay ô trống",
        },
        {
            "step": "Lọc các mẫu bị cắt trần giá (MEDV >= 50.0)",
            "rows_delta": -int(capped_removed),
            "rows_after": int(len(df_clean)),
            "ratio_pct": round(len(df_clean) / initial_rows * 100.0, 2),
            "note": "Loại 16 khu phố bị giới hạn trần $50k gây nhiễu ở biên phải phân phối",
        },
        {
            "step": "Loại cột RAD & đổi tên tiếng Anh dễ đọc",
            "rows_delta": 0,
            "rows_after": int(len(df_clean)),
            "ratio_pct": round(len(df_clean) / initial_rows * 100.0, 2),
            "note": f"Còn {len(FEATURE_NAMES)} đặc trưng đầu vào + 1 biến mục tiêu ({TARGET_NAME})",
        },
    ]

    report = {
        "initial_rows": int(initial_rows),
        "duplicates_removed": int(duplicates_removed),
        "invalid_removed": int(invalid_removed),
        "capped_removed": int(capped_removed),
        "cleaned_rows": int(len(df_clean)),
        "dropped_columns": list(DROPPED_RAW_FEATURES),
        "columns_standardized": list(df_clean.columns),
        "missing_after_clean": int(df_clean.isnull().sum().sum()),
        "cleaning_steps": cleaning_steps,
    }
    return df_clean, report


if __name__ == "__main__":
    df_c, rep = clean_boston_housing_data(RAW_DATA_PATH, CLEAN_DATA_PATH)
    print(f"Hoàn thành làm sạch dữ liệu Boston Housing: {rep['cleaned_rows']} mẫu x {df_c.shape[1]} cột -> {CLEAN_DATA_PATH.name}")
