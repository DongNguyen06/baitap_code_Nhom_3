import sys
import time
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.common import (
    RAW_CSV,
    LOGS_DIR,
    IMAGES_DIR,
    RANDOM_SEED,
    require_files,
    save_stage_result
)
from scripts.logger_utils import setup_logger, timed, log_environment
from data.scripts.eda import (
    inspect_data_structure,
    get_univariate_stats,
    detect_iqr_outliers,
    get_bivariate_analysis,
    plot_amount_distribution,
    plot_bivariate_category_fulfilment,
    plot_outliers_boxplot,
    plot_temporal_sales_trend,
    plot_geographic_sales_distribution,
    plot_correlation_heatmap
)
from scripts.report_builder import build_report_01, build_index

# Bảng giải thích vai trò và lý do giữ/loại cho toàn bộ 24 cột gốc
COLUMN_DECISIONS = {
    # 12 cột giữ lại
    "Date": ("Giữ", "Đặc trưng đầu vào", "Tách tháng và thứ trong tuần để nắm tính mùa vụ"),
    "Status": ("Giữ (chỉ để lọc)", "Làm sạch", "Dùng để lọc bỏ các đơn bị hủy rồi bỏ khỏi đầu vào"),
    "Fulfilment": ("Giữ", "Đặc trưng đầu vào", "Kênh xử lý đơn (Amazon hoặc người bán tự giao)"),
    "ship-service-level": ("Giữ", "Đặc trưng đầu vào", "Gói giao hàng (tiêu chuẩn hoặc giao nhanh)"),
    "Category": ("Giữ", "Đặc trưng đầu vào", "Ngành hàng thời trang — yếu tố chi phối mạnh nhất"),
    "Size": ("Giữ", "Đặc trưng đầu vào", "Kích cỡ sản phẩm (XS, S, M, L, XL...)"),
    "Courier Status": ("Giữ", "Đặc trưng đầu vào", "Trạng thái bàn giao bưu tá (điền 'Unshipped' nếu trống)"),
    "Qty": ("Giữ", "Đặc trưng đầu vào", "Số lượng đặt mua (lọc > 0, chuyển sang log_qty ở Chặng 2)"),
    "Amount": ("Giữ", "Biến mục tiêu", "Doanh số thực tế (INR) — giá trị cần dự đoán"),
    "ship-state": ("Giữ", "Đặc trưng đầu vào", "Bang nhận hàng (điền 'Other', gom Top 10 bang + 'Other')"),
    "promotion-ids": ("Giữ", "Đặc trưng đầu vào", "Rút gọn thành cờ 0/1: có hoặc không có khuyến mãi"),
    "B2B": ("Giữ", "Đặc trưng đầu vào", "Chuyển thành cờ 0/1: khách doanh nghiệp sỉ hay khách lẻ"),
    # 12 cột loại bỏ theo 4 nhóm lý do
    "currency": ("Loại", "Hằng số / rác / trùng thông tin", "Chỉ có 1 giá trị duy nhất là 'INR', không giúp phân biệt đơn"),
    "ship-country": ("Loại", "Hằng số / rác / trùng thông tin", "Chỉ có 1 giá trị duy nhất là 'IN' (Ấn Độ)"),
    "Unnamed: 22": ("Loại", "Hằng số / rác / trùng thông tin", "Cột rác từ file gốc (chỉ có False hoặc trống)"),
    "fulfilled-by": ("Loại", "Hằng số / rác / trùng thông tin", "Trống gần 70% và trùng 1-1 với Fulfilment = Merchant"),
    "Sales Channel ": ("Loại", "Hằng số / rác / trùng thông tin", "Sau khi lọc đơn hủy chỉ còn 100% 'Amazon.in'"),
    "index": ("Loại", "Mã định danh", "Chỉ là số thứ tự dòng, không mang quy luật dự đoán"),
    "Order ID": ("Loại", "Mã định danh", "Mã từng đơn hàng gần như duy nhất, không dùng cho đơn mới"),
    "SKU": ("Loại", "Mã sản phẩm quá chi tiết", "Hơn 7.000 mã rời rạc; đã có Category và Size đại diện"),
    "ASIN": ("Loại", "Mã sản phẩm quá chi tiết", "Hơn 7.000 mã sàn Amazon; trùng cấp với Category và Size"),
    "Style": ("Loại", "Mã sản phẩm quá chi tiết", "Hơn 1.300 mã kiểu dáng lẻ; đã có Category đại diện"),
    "ship-city": ("Loại", "Địa chỉ quá vụn", "Gần 9.000 tên thành phố viết không đồng nhất; đã có ship-state"),
    "ship-postal-code": ("Loại", "Địa chỉ quá vụn", "Hơn 9.400 mã bưu chính quá nhỏ lẻ; đã có ship-state")
}


def main(raw_csv_path: str = None, extra_handler=None, logger=None) -> dict:
    """
    Chặng 01: Khám phá dữ liệu thô (EDA — chỉ đọc 100%, không chỉnh sửa dữ liệu gốc),
    xuất 6 biểu đồ, lưu kết quả gọn vào outputs/stage_01.json và dựng báo cáo HTML.
    """
    t_start = time.time()

    if logger is None:
        logger, log_file = setup_logger(log_dir=LOGS_DIR, prefix="run_01_eda", extra_handler=extra_handler)
    else:
        log_file = getattr(logger, "log_file", "")

    logger.info("=" * 80)
    logger.info("BẮT ĐẦU CHẶNG 01: KHÁM PHÁ DỮ LIỆU THÔ (EDA - CHỈ ĐỌC 100%)")
    logger.info("=" * 80)
    log_environment(logger, seed=RANDOM_SEED)

    raw_path = Path(raw_csv_path) if raw_csv_path else RAW_CSV
    require_files(
        logger,
        [raw_path],
        hint=f"Vui lòng đặt tệp Amazon Sale Report.csv vào '{raw_path.parent}'."
    )

    with timed(logger, f"Nạp dữ liệu thô từ {raw_path.name}"):
        df_raw = pd.read_csv(raw_path, low_memory=False)
    logger.info(f"  • Dữ liệu thô: {len(df_raw):,} dòng x {df_raw.shape[1]} cột.")

    with timed(logger, "Khảo sát cấu trúc 24 cột, khuyết thiếu và trùng lặp"):
        struct_stats = inspect_data_structure(df_raw)
        cancelled_count = int(df_raw["Status"].astype(str).str.contains("Cancelled", case=False, na=False).sum())
        n_raw_states = int(df_raw["ship-state"].nunique(dropna=True))
        n_clean_states = int(df_raw["ship-state"].dropna().astype(str).str.strip().str.upper().nunique())

    with timed(logger, "Thống kê đơn biến và quét ngoại lai IQR cho doanh số Amount"):
        amount_stats = get_univariate_stats(df_raw, col="Amount")
        amount_valid = pd.to_numeric(df_raw["Amount"], errors="coerce").dropna()
        amount_valid = amount_valid[amount_valid > 0]
        amount_log_skew = round(float(np.log1p(amount_valid).skew()), 2)
        iqr_outliers = detect_iqr_outliers(amount_valid)

    with timed(logger, "Phân tích quan hệ hai biến, mùa vụ và tương quan số"):
        df_pos = df_raw.copy()
        df_pos["Amount"] = pd.to_numeric(df_pos["Amount"], errors="coerce")
        df_pos = df_pos[df_pos["Amount"] > 0].copy()

        bivariate_res = get_bivariate_analysis(df_pos, target="Amount")

        # Tính tương quan thực với Amount gốc trên các đơn có Amount > 0
        dates_raw = pd.to_datetime(df_raw["Date"], format="mixed", errors="coerce")
        date_min_str = dates_raw.min().strftime("%d/%m/%Y")
        date_max_str = dates_raw.max().strftime("%d/%m/%Y")
        march_rows_count = int((dates_raw.dt.month == 3).sum())

        dates = pd.to_datetime(df_pos["Date"], format="mixed", errors="coerce")
        dow = dates.dt.dayofweek.fillna(5).astype(int)
        is_wknd = dow.isin([5, 6]).astype(int)
        qty_s = pd.to_numeric(df_pos["Qty"], errors="coerce")
        corr_qty_amount = round(float(qty_s.corr(df_pos["Amount"])), 2)
        corr_dow_wknd = round(float(dow.corr(is_wknd)), 2)

        # Tổng doanh thu theo tháng chính (April, May, June) và TB ngày thường vs cuối tuần
        df_pos["MonthName"] = dates.dt.strftime("%B")
        month_totals = (df_pos.groupby("MonthName")["Amount"].sum() / 1e6).round(2).to_dict()
        weekday_mean = round(float(df_pos.loc[is_wknd == 0, "Amount"].mean()), 2)
        weekend_mean = round(float(df_pos.loc[is_wknd == 1, "Amount"].mean()), 2)

    with timed(logger, "Vẽ và lưu 6 biểu đồ EDA vào docs/images/"):
        fig1_path = IMAGES_DIR / "eda_01_amount_distribution.png"
        fig2_path = IMAGES_DIR / "eda_02_bivariate_category_fulfilment.png"
        fig3_path = IMAGES_DIR / "eda_03_outliers_boxplot.png"
        fig4_path = IMAGES_DIR / "eda_04_temporal_sales_trend.png"
        fig5_path = IMAGES_DIR / "eda_05_geographic_sales_distribution.png"
        fig6_path = IMAGES_DIR / "eda_06_correlation_heatmap.png"

        plot_amount_distribution(df_raw, save_path=fig1_path)
        plot_bivariate_category_fulfilment(df_raw, save_path=fig2_path)
        plot_outliers_boxplot(df_raw, save_path=fig3_path)
        plot_temporal_sales_trend(df_raw, save_path=fig4_path)
        plot_geographic_sales_distribution(df_raw, save_path=fig5_path)
        plot_correlation_heatmap(df_raw, save_path=fig6_path)

    # Bảng gọn các cột thực sự có dữ liệu trống (bỏ các cột 0% cho dễ đọc)
    missing_summary = [
        {
            "column": col,
            "missing_count": int(cnt),
            "missing_pct": float(struct_stats["missing_pct"][col])
        }
        for col, cnt in struct_stats["missing_counts"].items()
        if cnt > 0
    ]

    # Bảng tổng kiểm toàn bộ 24 cột gốc (Giữ 12 / Loại 12)
    column_audit = []
    for col in struct_stats["columns"]:
        decision, group, reason = COLUMN_DECISIONS.get(col, ("Loại", "Khác", "Không sử dụng"))
        column_audit.append({
            "column": col,
            "missing_pct": float(struct_stats["missing_pct"][col]),
            "nunique": int(struct_stats["nunique"][col]),
            "decision": decision,
            "group": group,
            "reason": reason
        })

    total_duration = round(time.time() - t_start, 2)

    stage_data = {
        "stage": "01",
        "status": "success",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "duration_sec": total_duration,
        "log_file": Path(str(log_file)).name if log_file else "",
        "metrics": {
            "raw_rows": len(df_raw),
            "raw_cols": df_raw.shape[1],
            "kept_cols": 12,
            "dropped_cols": df_raw.shape[1] - 12,
            "raw_duplicates": struct_stats["n_duplicates"],
            "cancelled_count": cancelled_count,
            "amount_mean": round(amount_stats["mean"], 2),
            "amount_median": round(amount_stats["median"], 2),
            "amount_std": round(amount_stats["std"], 2),
            "amount_skewness": round(amount_stats["skewness"], 2),
            "amount_log_skewness": amount_log_skew,
            "iqr_q1": round(iqr_outliers["q1"], 2),
            "iqr_q3": round(iqr_outliers["q3"], 2),
            "iqr_value": round(iqr_outliers["iqr"], 2),
            "iqr_upper_bound": round(iqr_outliers["upper_bound"], 2),
            "amount_outliers_count": iqr_outliers["n_outliers"],
            "amount_outliers_ratio": round(iqr_outliers["outlier_pct"], 2),
            "n_raw_states": n_raw_states,
            "n_clean_states": n_clean_states,
            "corr_qty_amount": corr_qty_amount,
            "corr_dow_weekend": corr_dow_wknd,
            "date_min": date_min_str,
            "date_max": date_max_str,
            "march_rows_count": march_rows_count,
            "month_april_m": month_totals.get("April", 0.0),
            "month_may_m": month_totals.get("May", 0.0),
            "month_june_m": month_totals.get("June", 0.0),
            "weekday_mean_inr": weekday_mean,
            "weekend_mean_inr": weekend_mean
        },
        "tables": {
            "missing_summary": missing_summary,
            "column_audit": column_audit,
            "category_stats": bivariate_res.get("category_stats", pd.DataFrame()).head(10).to_dict(orient="records"),
            "fulfilment_stats": bivariate_res.get("fulfilment_stats", pd.DataFrame()).to_dict(orient="records"),
            "state_stats": bivariate_res.get("ship_state_stats", pd.DataFrame()).head(10).to_dict(orient="records"),
            "eta_squared": bivariate_res.get("eta_squared", {})
        },
        "figures": [
            fig1_path.name,
            fig2_path.name,
            fig3_path.name,
            fig4_path.name,
            fig5_path.name,
            fig6_path.name
        ]
    }
    save_stage_result("01", stage_data)
    build_report_01()
    build_index()

    logger.info(f"HOÀN THÀNH CHẶNG 01 TRONG {total_duration:.2f}s.")
    return stage_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chặng 01: Khám phá dữ liệu bán hàng (EDA)")
    parser.add_argument("--raw-csv", type=str, default=str(RAW_CSV), help="Đường dẫn tới tệp Amazon Sale Report.csv")
    args = parser.parse_args()
    main(raw_csv_path=args.raw_csv)
