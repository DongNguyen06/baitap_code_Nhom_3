"""
Module làm sạch dữ liệu thô Amazon Sale Report (nguồn duy nhất cho cả script và notebook).
Quy tắc làm sạch dựa trên bằng chứng EDA ở Chặng 1:
1. Loại đơn hủy (Status chứa 'Cancelled').
2. Loại đơn lỗi / tặng 0 đồng (Amount <= 0, Qty <= 0 hoặc khuyết).
3. Chỉ giữ 9 cột nghiệp vụ có ích (cắt bỏ 15 cột thuộc 5 nhóm: hằng số/rác, mã ID, mã SP vụn, địa chỉ vụn và 3 cột không tạo chênh lệch giá trị đơn là Fulfilment, ship-service-level, Courier Status).
4. Khử bản ghi trùng lặp trước khi chia Train/Test.
5. Điền khuyết theo quy tắc từng dòng (không tính thống kê toàn tập -> không rò rỉ dữ liệu).
"""
from pathlib import Path
import sys
from typing import Dict, Any, Optional, Tuple, Union
import pandas as pd

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# 9 cột nghiệp vụ giữ lại sau khi sàng lọc từ 24 cột gốc theo bằng chứng EDA ở Chặng 1
CORE_COLUMNS = [
    "Date", "Status", "Category", "Size", "Qty",
    "Amount", "ship-state", "promotion-ids", "B2B"
]


def handle_missing_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Khử dòng trùng lặp và điền khuyết thiếu theo quy tắc từng dòng (chống rò rỉ)."""
    df_clean = df.drop_duplicates().copy()

    if "promotion-ids" in df_clean.columns:
        df_clean["promotion-ids"] = df_clean["promotion-ids"].fillna("No_Promotion")  # Không có mã giảm giá

    if "ship-state" in df_clean.columns:
        df_clean["ship-state"] = df_clean["ship-state"].fillna("Other")               # Không tính mode toàn tập -> tránh rò rỉ

    return df_clean


def clean_sales_dataframe(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Làm sạch DataFrame thô và trả về (bảng sạch, thống kê số dòng bị loại ở từng bước)."""
    n_raw = len(df_raw)

    # 1. Loại đơn hủy vì không phát sinh doanh thu thực
    if "Status" in df_raw.columns:
        is_cancelled = df_raw["Status"].astype(str).str.contains("Cancelled", case=False, na=False)
        n_cancelled = int(is_cancelled.sum())
        df_clean = df_raw[~is_cancelled].copy()
    else:
        n_cancelled = 0
        df_clean = df_raw.copy()

    # 2. Loại đơn thiếu hoặc không hợp lệ (Amount <= 0 hoặc Qty <= 0)
    cond_valid = pd.Series(True, index=df_clean.index)
    if "Amount" in df_clean.columns:
        cond_valid &= df_clean["Amount"].notna() & (df_clean["Amount"] > 0)
    if "Qty" in df_clean.columns:
        cond_valid &= df_clean["Qty"].notna() & (df_clean["Qty"] > 0)

    n_invalid = int((~cond_valid).sum())
    df_clean = df_clean[cond_valid].copy()

    # 3. Chỉ giữ 9 cột nghiệp vụ có tác dụng dự đoán (bỏ 15 cột thừa/trùng/không tín hiệu)
    cols_present = [c for c in CORE_COLUMNS if c in df_clean.columns]
    if cols_present:
        df_clean = df_clean[cols_present]

    # 4 & 5. Khử trùng lặp và điền giá trị khuyết thiếu theo từng dòng
    n_before_dedup = len(df_clean)
    df_clean = handle_missing_and_duplicates(df_clean)
    n_duplicates = n_before_dedup - len(df_clean)

    stats = {
        "raw_rows": n_raw,
        "cancelled_removed": n_cancelled,
        "invalid_amount_qty_removed": n_invalid,
        "duplicates_removed": n_duplicates,
        "clean_rows": len(df_clean)
    }
    return df_clean, stats


def clean_amazon_sales_data(
    raw_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None
) -> pd.DataFrame:
    """Đọc tệp CSV thô, làm sạch bằng clean_sales_dataframe và lưu ra đĩa (nếu truyền output_path)."""
    df_raw = pd.read_csv(raw_path, low_memory=False)
    df_clean, _ = clean_sales_dataframe(df_raw)

    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(p, index=False)

    return df_clean


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent.parent
    raw_file = base_dir / "data" / "raw" / "Amazon Sale Report.csv"
    out_file = base_dir / "data" / "processed" / "clean_amazon_sales.csv"
    print("Bắt đầu tiền xử lý dữ liệu Amazon Sale Report...")
    df_result = clean_amazon_sales_data(raw_file, out_file)
    print(f"Hoàn thành làm sạch: {len(df_result):,} dòng sạch ({df_result.shape[1]} cột) lưu tại: {out_file}")
