"""
Module tạo đặc trưng (Feature Engineering) và xây dựng dây chuyền tiền xử lý cho Practice 2.
- Tái sử dụng hàm làm sạch duy nhất từ data/scripts/data_preprocessing.py.
- Tạo 11 đặc trưng đầu vào (5 đặc trưng số + 6 đặc trưng phân loại), dùng log_qty = log1p(Qty)
  để quan hệ giữa số lượng và log1p(Amount) trở thành tuyến tính.
"""
from pathlib import Path
import sys
from typing import Tuple, List, Dict, Any, Optional, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from data.scripts.data_preprocessing import clean_sales_dataframe

# Top 10 bang có doanh thu lớn nhất tại Ấn Độ (nhóm phần còn lại vào 'Other')
TOP_10_STATES = [
    "MAHARASHTRA", "KARNATAKA", "TELANGANA", "UTTAR PRADESH", "TAMIL NADU",
    "DELHI", "KERALA", "WEST BENGAL", "ANDHRA PRADESH", "HARYANA"
]

# Bảng chuẩn hóa cách viết tên ngành hàng (khớp đúng nhãn gốc trong dữ liệu huấn luyện)
CATEGORY_LOOKUP = {
    "set": "Set",
    "kurta": "kurta",
    "western dress": "Western Dress",
    "top": "Top",
    "ethnic dress": "Ethnic Dress",
    "blouse": "Blouse",
    "bottom": "Bottom",
    "saree": "Saree",
    "dupatta": "Dupatta"
}

# Danh sách cố định 11 đặc trưng đầu vào (5 số + 6 phân loại)
NUMERIC_COLS = ["log_qty", "month", "day_of_week", "is_promoted", "is_b2b"]
CATEGORICAL_COLS = ["Category", "Size", "Fulfilment", "ship-service-level", "Courier Status", "state_grouped"]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


def clean_raw_sales_data(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Gọi thống nhất quy trình làm sạch từ data/scripts/data_preprocessing.py."""
    return clean_sales_dataframe(df_raw)


def extract_domain_features(
    df: pd.DataFrame,
    top_states: Optional[List[str]] = None
) -> pd.DataFrame:
    """Trích xuất các đặc trưng nghiệp vụ thương mại điện tử (số lượng log, thời gian, khuyến mãi, B2B, địa lý)."""
    df_features = df.copy()

    # 1. Biến đổi số lượng bằng log1p: vì Amount = Qty * Đơn giá => log(Amount) tuyến tính theo log(Qty)
    if "Qty" in df_features.columns:
        qty_vals = pd.to_numeric(df_features["Qty"], errors="coerce").fillna(1).clip(lower=0)
        df_features["log_qty"] = np.log1p(qty_vals)
    elif "log_qty" not in df_features.columns:
        df_features["log_qty"] = float(np.log1p(1.0))

    # 2. Đặc trưng thời gian từ ngày đặt hàng: tháng, thứ trong tuần, cờ cuối tuần
    if "Date" in df_features.columns and df_features["Date"].notna().any():
        dates = pd.to_datetime(df_features["Date"], format="mixed", errors="coerce")
        day_of_week = dates.dt.dayofweek
        df_features["month"] = dates.dt.month.fillna(4).astype(int)
        df_features["day_of_week"] = day_of_week.fillna(5).astype(int)
        df_features["is_weekend"] = day_of_week.isin([5, 6]).astype(int)
    else:
        if "month" not in df_features.columns or df_features["month"].isna().all():
            df_features["month"] = 4
        else:
            df_features["month"] = df_features["month"].fillna(4).astype(int)

        if "day_of_week" not in df_features.columns or df_features["day_of_week"].isna().all():
            df_features["day_of_week"] = 5
        else:
            df_features["day_of_week"] = df_features["day_of_week"].fillna(5).astype(int)

        df_features["is_weekend"] = df_features["day_of_week"].isin([5, 6]).astype(int)

    # 3. Cờ khuyến mãi (1 = có áp mã giảm giá, 0 = không có)
    if "promotion-ids" in df_features.columns:
        promotions = df_features["promotion-ids"].astype("string").str.strip()
        df_features["is_promoted"] = (
            promotions.notna()
            & promotions.ne("")
            & promotions.str.casefold().ne("no_promotion")
        ).astype(int)
    elif "is_promoted" not in df_features.columns:
        df_features["is_promoted"] = 0

    # 4. Cờ khách mua sỉ doanh nghiệp (1 = B2B, 0 = khách lẻ)
    if "B2B" in df_features.columns:
        b2b = df_features["B2B"].astype("string").str.strip().str.casefold()
        df_features["is_b2b"] = b2b.isin({"true", "1", "1.0", "yes", "y"}).astype(int)
    elif "is_b2b" not in df_features.columns:
        df_features["is_b2b"] = 0

    # 5. Gom nhóm bang nhận hàng: giữ Top 10 bang lớn, phần còn lại gộp vào 'Other'
    states = top_states if top_states is not None else TOP_10_STATES
    normalized_states = {str(state).strip().upper() for state in states}
    if "ship-state" in df_features.columns:
        ship_states = df_features["ship-state"].astype("string").str.strip().str.upper()
        df_features["state_grouped"] = ship_states.where(
            ship_states.isin(normalized_states), "Other"
        ).fillna("Other")
    elif "state_grouped" not in df_features.columns:
        df_features["state_grouped"] = "Other"

    return df_features


def transform_target_log(target: Union[pd.Series, np.ndarray]) -> np.ndarray:
    """Biến đổi biến mục tiêu bằng y_log = log(1 + Amount) để nén độ lệch phải."""
    return np.log1p(np.asarray(target, dtype=np.float64))


def detect_collinear_features(
    df_features: pd.DataFrame,
    threshold: float = 0.6
) -> List[Tuple[str, str, float]]:
    """Quét tương quan Pearson giữa các đặc trưng số ứng viên để tìm cặp đa cộng tuyến (|r| > threshold)."""
    exclude_cols = {"Amount", "Amount_log"}
    if "log_qty" in df_features.columns:
        exclude_cols.add("Qty") # Đã thay thế Qty gốc bằng log_qty

    numeric_df = df_features.select_dtypes(include=[np.number]).drop(
        columns=[c for c in exclude_cols if c in df_features.columns]
    )
    corr_matrix = numeric_df.corr(method="pearson")
    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    collinear_pairs = []
    for col in upper_triangle.columns:
        for row in upper_triangle.index:
            r = upper_triangle.loc[row, col]
            if pd.notna(r) and abs(r) > threshold:
                collinear_pairs.append((row, col, round(float(r), 4)))

    return collinear_pairs


def split_train_test(
    df_features: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, np.ndarray, np.ndarray]:
    """Chọn đúng 11 đặc trưng đầu vào (bỏ is_weekend và các cột thô đã xử lý), chia 80/20 và lấy log(Amount)."""
    target_col = "Amount"
    if target_col not in df_features.columns:
        raise KeyError(f"Thiếu cột mục tiêu '{target_col}' trong DataFrame.")

    selected_cols = [c for c in FEATURE_COLS if c in df_features.columns]
    X = df_features[selected_cols].copy()
    y_raw = df_features[target_col].to_numpy(dtype=np.float64)

    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X, y_raw, test_size=test_size, random_state=random_state
    )

    y_train = pd.Series(transform_target_log(y_train_raw), index=X_train.index, name="Amount_log")
    y_test = pd.Series(transform_target_log(y_test_raw), index=X_test.index, name="Amount_log")

    return X_train, X_test, y_train, y_test, y_train_raw, y_test_raw


def build_column_transformer(
    numeric_cols: List[str],
    categorical_cols: List[str]
) -> ColumnTransformer:
    """Tạo bộ tiền xử lý gồm StandardScaler cho biến số và OneHotEncoder cho biến phân loại."""
    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if categorical_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols))

    if not transformers:
        raise ValueError("Không có cột nào để tiền xử lý.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def export_train_test_csv(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train_raw: np.ndarray,
    y_test_raw: np.ndarray,
    output_dir: Union[str, Path]
) -> Tuple[Path, Path]:
    """Xuất tệp train.csv và test.csv gồm 11 đặc trưng đầu vào + cột doanh số thật Amount."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_data = X_train.copy()
    test_data = X_test.copy()
    train_data["Amount"] = np.asarray(y_train_raw).reshape(-1)
    test_data["Amount"] = np.asarray(y_test_raw).reshape(-1)

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)

    return train_path, test_path


def load_pipeline_and_splits(
    data_path: Union[str, Path],
    preprocessor_path: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """Nạp gói dữ liệu train/test và bộ tiền xử lý ColumnTransformer từ đĩa."""
    data_p = Path(data_path)
    if not data_p.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {data_p}")

    loaded_dict = joblib.load(data_p)
    if preprocessor_path is not None:
        prep_p = Path(preprocessor_path)
        if prep_p.exists():
            loaded_dict["preprocessor"] = joblib.load(prep_p)

    return loaded_dict


def prepare_sample_from_dict(sample_dict: Dict[str, Any]) -> pd.DataFrame:
    """Chuyển thông tin một đơn hàng mới (dict) thành bảng 11 đặc trưng khớp với mô hình để dự đoán."""
    df_raw = pd.DataFrame([sample_dict])
    df_feat = extract_domain_features(df_raw)

    # Chuẩn hóa chữ hoa/thường cho các cột chữ để khớp nhãn đã học trong OneHotEncoder
    if "Category" in df_feat.columns and pd.notna(df_feat["Category"].iloc[0]):
        c_val = str(df_feat["Category"].iloc[0]).strip().lower()
        df_feat["Category"] = CATEGORY_LOOKUP.get(c_val, df_feat["Category"].iloc[0])

    if "Fulfilment" in df_feat.columns and pd.notna(df_feat["Fulfilment"].iloc[0]):
        df_feat["Fulfilment"] = str(df_feat["Fulfilment"].iloc[0]).strip().title()

    if "ship-service-level" in df_feat.columns and pd.notna(df_feat["ship-service-level"].iloc[0]):
        df_feat["ship-service-level"] = str(df_feat["ship-service-level"].iloc[0]).strip().title()

    if "Courier Status" in df_feat.columns and pd.notna(df_feat["Courier Status"].iloc[0]):
        df_feat["Courier Status"] = str(df_feat["Courier Status"].iloc[0]).strip().title()

    if "Size" in df_feat.columns and pd.notna(df_feat["Size"].iloc[0]):
        sz_val = str(df_feat["Size"].iloc[0]).strip().upper()
        df_feat["Size"] = "Free" if sz_val == "FREE" else sz_val

    for col in FEATURE_COLS:
        if col not in df_feat.columns:
            df_feat[col] = 0 if col in NUMERIC_COLS else "Other"

    return df_feat[FEATURE_COLS]
