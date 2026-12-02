import sys
import time
import argparse
from pathlib import Path
from datetime import datetime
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
    save_stage_result,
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
    plot_correlation_heatmap,
)
from scripts.report_builder import build_report_01, build_index

# Bảng quyết định xử lý 24 cột gốc (áp dụng ở Chặng 2 — Làm sạch & FE; giữ 9 cột / loại 15 cột theo 5 nhóm)
COLUMN_DECISIONS = {
    # 9 cột giữ lại (gồm Status chỉ dùng lọc đơn hủy, Amount là biến mục tiêu, 7 cột dùng tạo 7 đặc trưng đầu vào)
    "Date": ("Giữ", "Đặc trưng đầu vào", "Chỉ tách tháng (month) vì doanh số biến động theo tháng; không tách thứ vì 7 thứ phẳng lì"),
    "Status": ("Giữ (chỉ để lọc)", "Làm sạch", "Dùng để lọc bỏ các đơn bị hủy (Cancelled) rồi bỏ khỏi đầu vào"),
    "Category": ("Giữ", "Đặc trưng đầu vào", "Ngành hàng thời trang — yếu tố tạo chênh lệch giá trị đơn mạnh nhất (η² cao nhất)"),
    "Size": ("Giữ", "Đặc trưng đầu vào", "Kích cỡ trang phục (cỡ đại 4XL–6XL có doanh số TB cao hơn rõ rệt)"),
    "Qty": ("Giữ", "Đặc trưng đầu vào", "Số lượng đặt mua (lọc Qty > 0 rồi nén log1p thành log_qty ở Chặng 2)"),
    "Amount": ("Giữ", "Biến mục tiêu", "Doanh số thực tế (INR) — lọc > 0 rồi nén log1p khi huấn luyện ở Chặng 2"),
    "ship-state": ("Giữ", "Đặc trưng đầu vào", "Bang nhận hàng (chuẩn hóa chữ hoa, điền 'Other', gom Top 10 bang + 'Other')"),
    "promotion-ids": ("Giữ", "Đặc trưng đầu vào", "Đơn có mã KM cao hơn đơn trống ~75 INR → rút thành cờ nhị phân 0/1 (is_promoted)"),
    "B2B": ("Giữ", "Đặc trưng đầu vào", "Phân biệt đơn khách doanh nghiệp sỉ vs khách lẻ → đổi bool sang cờ 0/1 (is_b2b)"),
    # 15 cột loại bỏ theo 5 nhóm lý do từ bằng chứng EDA
    "currency": ("Loại", "Hằng số / rác / trùng thông tin", "Chỉ có 1 giá trị duy nhất là 'INR', không giúp phân biệt đơn"),
    "ship-country": ("Loại", "Hằng số / rác / trùng thông tin", "Chỉ có 1 giá trị duy nhất là 'IN' (Ấn Độ)"),
    "Unnamed: 22": ("Loại", "Hằng số / rác / trùng thông tin", "Cột rác từ tệp gốc (chỉ có False hoặc trống)"),
    "fulfilled-by": ("Loại", "Hằng số / rác / trùng thông tin", "Trống gần 70% và trùng 100% với Fulfilment = Merchant"),
    "Sales Channel ": ("Loại", "Hằng số / rác / trùng thông tin", "100% đơn có doanh số đều là 'Amazon.in'"),
    "index": ("Loại", "Mã định danh", "Chỉ là số thứ tự dòng, không mang quy luật dự đoán"),
    "Order ID": ("Loại", "Mã định danh", "Mã từng đơn hàng gần như duy nhất, không dùng cho đơn mới"),
    "SKU": ("Loại", "Mã sản phẩm quá chi tiết", "Hơn 7.000 mã rời rạc; đã có Category và Size đại diện"),
    "ASIN": ("Loại", "Mã sản phẩm quá chi tiết", "Hơn 7.000 mã sàn Amazon; trùng cấp với Category và Size"),
    "Style": ("Loại", "Mã sản phẩm quá chi tiết", "Hơn 1.300 mã kiểu dáng lẻ; đã có Category đại diện"),
    "ship-city": ("Loại", "Địa chỉ quá vụn", "Gần 9.000 tên thành phố viết không đồng nhất; đã có ship-state"),
    "ship-postal-code": ("Loại", "Địa chỉ quá vụn", "Hơn 9.400 mã bưu chính quá nhỏ lẻ; đã có ship-state"),
    "Fulfilment": ("Loại", "Không tạo chênh lệch giá trị đơn", "Doanh số TB Amazon (649.5) ≈ Merchant (646.5 INR), η² ≈ 0.0000"),
    "ship-service-level": ("Loại", "Không tạo chênh lệch giá trị đơn", "Trùng tới >99% với Fulfilment (Amazon↔Expedited, Merchant↔Standard), η² ≈ 0"),
    "Courier Status": ("Loại", "Không tạo chênh lệch giá trị đơn", "Trạng thái bàn giao sau khi đặt đơn, η² ≈ 0.0005, trên 99% đơn sạch là Shipped"),
}


def _build_categorical_overview(df_raw: pd.DataFrame, bivariate_res: dict, ful_svc_match_pct: float) -> list:
    """Tạo bảng tổng hợp đầy đủ 8 cột phân loại gốc từ dữ liệu thô (chưa chỉnh sửa)."""
    eta_map = bivariate_res.get("eta_squared", {})
    meta_info = {
        "Category": (
            "Set TB 833.4 INR cao gần gấp đôi kurta (455.9 INR) và Bottom (358.7 INR)",
            "Giữ — yếu tố chi phối mạnh nhất",
        ),
        "promotion-ids": (
            "Đơn có mã KM TB 674.2 INR vs đơn trống 599.7 INR (chênh +74.6 INR), nhưng có 5,787 chuỗi mã rời rạc",
            "Rút gọn thành cờ 0/1 (is_promoted) ở Chặng 2",
        ),
        "ship-state": (
            "Có khác biệt vùng miền (Haryana/UP ~702–705 vs Tamil Nadu ~613 INR); 69 cách viết hoa/thường",
            "Chuẩn hóa chữ hoa & gom Top 10 bang + 'Other'",
        ),
        "Size": (
            "Cỡ đại 4XL–6XL TB ~808–820 INR cao rõ rệt so với Free (576.4 INR) và XXL (623.2 INR)",
            "Giữ — có phân hóa giá trị theo nhóm kích cỡ",
        ),
        "ship-service-level": (
            f"Trùng khớp {ful_svc_match_pct:.2f}% với Fulfilment (Expedited↔Amazon, Standard↔Merchant)",
            "Đề xuất loại ở Chặng 2 (trùng lặp, η² rất thấp)",
        ),
        "Courier Status": (
            "Trạng thái vận chuyển phát sinh sau đặt đơn; Shipped (649.0) ≈ Unshipped (662.5 INR)",
            "Đề xuất loại ở Chặng 2 (trạng thái sau đơn, η² ≈ 0)",
        ),
        "B2B": (
            "Đơn doanh nghiệp sỉ TB 701.3 INR vs khách lẻ 648.2 INR (+53.1 INR), chiếm 0.65% tổng đơn",
            "Đổi bool sang cờ 0/1 (is_b2b) để nhận diện đơn sỉ",
        ),
        "Fulfilment": (
            "Amazon TB 649.5 INR gần như bằng Merchant 646.5 INR (chênh chỉ 3 INR dù số lượng đơn gấp đôi)",
            "Đề xuất loại ở Chặng 2 (không phân biệt giá trị đơn)",
        ),
    }

    rows = []
    for col, eta_val in eta_map.items():
        if col == "promotion-ids":
            n_uniq_txt = "2 nhóm (có/trống) từ 5,787 mã"
        else:
            n_uniq_txt = str(int(df_raw[col].nunique(dropna=True)))
        hl, guide = meta_info.get(col, ("—", "—"))
        rows.append({
            "column": col,
            "nunique": n_uniq_txt,
            "eta_squared": float(eta_val),
            "eta_pct": round(float(eta_val) * 100.0, 2),
            "highlight": hl,
            "guidance": guide,
        })
    return rows


def main(raw_csv_path: str = None, extra_handler=None, logger=None) -> dict:
    """
    Chặng 01: Khám phá dữ liệu thô (EDA — chỉ đọc 100%, không biến đổi log, không tạo cột lạ),
    xuất 6 biểu đồ nguyên bản, lưu kết quả gọn vào outputs/stage_01.json và dựng Báo cáo 01.
    """
    t_start = time.time()

    if logger is None:
        logger, log_file = setup_logger(log_dir=LOGS_DIR, prefix="run_01_eda", extra_handler=extra_handler)
    else:
        log_file = getattr(logger, "log_file", "")

    logger.info("=" * 80)
    logger.info("BẮT ĐẦU CHẶNG 01: KHÁM PHÁ DỮ LIỆU THÔ (EDA THUẦN NGUYÊN BẢN — CHỈ ĐỌC 100%)")
    logger.info("=" * 80)
    log_environment(logger, seed=RANDOM_SEED)

    raw_path = Path(raw_csv_path) if raw_csv_path else RAW_CSV
    require_files(
        logger,
        [raw_path],
        hint=f"Vui lòng đặt tệp Amazon Sale Report.csv vào '{raw_path.parent}'.",
    )

    with timed(logger, f"Nạp dữ liệu thô từ {raw_path.name}"):
        df_raw = pd.read_csv(raw_path, low_memory=False)
    logger.info(f"  • Dữ liệu thô: {len(df_raw):,} dòng x {df_raw.shape[1]} cột.")

    with timed(logger, "Khảo sát cấu trúc 24 cột gốc, khuyết thiếu và độ trùng lặp giữa các cột"):
        struct_stats = inspect_data_structure(df_raw)
        cancelled_count = int(df_raw["Status"].astype(str).str.contains("Cancelled", case=False, na=False).sum())
        cancelled_pct = round(cancelled_count / max(1, len(df_raw)) * 100.0, 2)
        n_raw_states = int(df_raw["ship-state"].nunique(dropna=True))
        n_clean_states = int(df_raw["ship-state"].dropna().astype(str).str.strip().str.upper().nunique())

        # Kiểm tra độ trùng khớp trực tiếp trên bảng thô (Fulfilment vs ship-service-level & fulfilled-by)
        ful_svc_match = (
            ((df_raw["Fulfilment"] == "Amazon") & (df_raw["ship-service-level"] == "Expedited"))
            | ((df_raw["Fulfilment"] == "Merchant") & (df_raw["ship-service-level"] == "Standard"))
        )
        fulfilment_service_match_pct = round(float(ful_svc_match.mean()) * 100.0, 2)

        ful_by_match = (df_raw["Fulfilment"] == "Merchant") == df_raw["fulfilled-by"].notna()
        fulfilled_by_merchant_match_pct = round(float(ful_by_match.mean()) * 100.0, 2)

        qty_raw = pd.to_numeric(df_raw["Qty"], errors="coerce")
        qty_zero_count = int((qty_raw == 0).sum())
        qty_one_count = int((qty_raw == 1).sum())
        qty_one_pct = round(qty_one_count / max(1, len(df_raw)) * 100.0, 2)

    with timed(logger, "Thống kê đơn biến và quét ngoại lai IQR cho doanh số gốc Amount"):
        amt_raw = pd.to_numeric(df_raw["Amount"], errors="coerce")
        amount_null_count = int(amt_raw.isna().sum())
        amount_zero_count = int((amt_raw == 0).sum())
        amount_non_null = amt_raw.dropna()
        amount_stats = get_univariate_stats(df_raw, col="Amount")
        iqr_outliers = detect_iqr_outliers(amount_non_null)

    with timed(logger, "Phân tích đầy đủ 8 cột phân loại gốc, thời gian và tương quan 3 biến số gốc"):
        bivariate_res = get_bivariate_analysis(df_raw, target="Amount")

        # Tương quan thuần 3 biến số / nhị phân gốc có nghĩa định lượng (Qty, B2B, Amount)
        raw_num = pd.DataFrame({
            "Qty": qty_raw,
            "B2B": df_raw["B2B"].astype(int),
            "Amount": amt_raw,
        })
        raw_corr = raw_num.corr(method="pearson")
        corr_qty_amount = round(float(raw_corr.loc["Qty", "Amount"]), 4)
        corr_b2b_amount = round(float(raw_corr.loc["B2B", "Amount"]), 4)
        corr_qty_b2b = round(float(raw_corr.loc["Qty", "B2B"]), 4)

        # Thời gian đọc trực tiếp từ cột Date gốc trên cùng tập Amount không trống
        dates_raw = pd.to_datetime(df_raw["Date"], format="mixed", errors="coerce")
        date_min_str = dates_raw.min().strftime("%d/%m/%Y")
        date_max_str = dates_raw.max().strftime("%d/%m/%Y")
        march_rows_count = int((dates_raw.dt.month == 3).sum())

        df_amt = df_raw.loc[amt_raw.notna(), ["Date", "Amount"]].copy()
        df_amt["Amount"] = amt_raw.loc[amt_raw.notna()]
        dates_amt = pd.to_datetime(df_amt["Date"], format="mixed", errors="coerce")
        df_amt["_MonthName"] = dates_amt.dt.strftime("%B")
        df_amt["_DayName"] = dates_amt.dt.day_name()
        is_wknd = dates_amt.dt.dayofweek.isin([5, 6])

        month_grp = df_amt.groupby("_MonthName")["Amount"].agg(total="sum", mean="mean")
        month_totals = (month_grp["total"] / 1e6).round(2).to_dict()
        month_means = month_grp["mean"].round(2).to_dict()

        dow_means = df_amt.groupby("_DayName")["Amount"].mean()
        dow_min_mean = round(float(dow_means.min()), 2)
        dow_max_mean = round(float(dow_means.max()), 2)
        weekday_mean = round(float(df_amt.loc[~is_wknd, "Amount"].mean()), 2)
        weekend_mean = round(float(df_amt.loc[is_wknd, "Amount"].mean()), 2)

        categorical_overview = _build_categorical_overview(df_raw, bivariate_res, fulfilment_service_match_pct)

    with timed(logger, "Vẽ và lưu 6 biểu đồ EDA thuần nguyên bản vào docs/images/"):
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

    missing_summary = [
        {
            "column": col,
            "missing_count": int(cnt),
            "missing_pct": float(struct_stats["missing_pct"][col]),
        }
        for col, cnt in struct_stats["missing_counts"].items()
        if cnt > 0
    ]

    column_audit = []
    for col in struct_stats["columns"]:
        decision, group, reason = COLUMN_DECISIONS.get(col, ("Loại", "Khác", "Không sử dụng"))
        column_audit.append({
            "column": col,
            "missing_pct": float(struct_stats["missing_pct"][col]),
            "nunique": int(struct_stats["nunique"][col]),
            "decision": decision,
            "group": group,
            "reason": reason,
        })

    kept_cols_cnt = sum(1 for r in column_audit if r["decision"].startswith("Giữ"))
    state_df = bivariate_res.get("ship_state_stats", pd.DataFrame())
    top10_state_share_pct = (
        round(float(state_df["cum_share_pct"].iloc[min(9, len(state_df) - 1)]), 2)
        if len(state_df) > 0 and "cum_share_pct" in state_df.columns
        else 0.0
    )
    states_under_1pct_count = int((state_df["share_pct"] < 1.0).sum()) if len(state_df) > 0 else 0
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
            "kept_cols": kept_cols_cnt,
            "dropped_cols": df_raw.shape[1] - kept_cols_cnt,
            "raw_duplicates": struct_stats["n_duplicates"],
            "cancelled_count": cancelled_count,
            "cancelled_pct": cancelled_pct,
            "amount_null_count": amount_null_count,
            "amount_zero_count": amount_zero_count,
            "amount_valid_count": int(len(amount_non_null)),
            "qty_zero_count": qty_zero_count,
            "qty_one_count": qty_one_count,
            "qty_one_pct": qty_one_pct,
            "amount_mean": round(amount_stats["mean"], 2),
            "amount_median": round(amount_stats["median"], 2),
            "amount_std": round(amount_stats["std"], 2),
            "amount_min": round(amount_stats["min"], 2),
            "amount_max": round(amount_stats["max"], 2),
            "iqr_q1": round(iqr_outliers["q1"], 2),
            "iqr_q3": round(iqr_outliers["q3"], 2),
            "iqr_value": round(iqr_outliers["iqr"], 2),
            "iqr_upper_bound": round(iqr_outliers["upper_bound"], 2),
            "amount_outliers_count": iqr_outliers["n_outliers"],
            "amount_outliers_ratio": round(iqr_outliers["outlier_pct"], 2),
            "n_raw_states": n_raw_states,
            "n_clean_states": n_clean_states,
            "top10_state_share_pct": top10_state_share_pct,
            "states_under_1pct_count": states_under_1pct_count,
            "fulfilment_service_match_pct": fulfilment_service_match_pct,
            "fulfilled_by_merchant_match_pct": fulfilled_by_merchant_match_pct,
            "corr_qty_amount": corr_qty_amount,
            "corr_b2b_amount": corr_b2b_amount,
            "corr_qty_b2b": corr_qty_b2b,
            "date_min": date_min_str,
            "date_max": date_max_str,
            "march_rows_count": march_rows_count,
            "month_april_m": month_totals.get("April", 0.0),
            "month_may_m": month_totals.get("May", 0.0),
            "month_june_m": month_totals.get("June", 0.0),
            "month_april_mean": month_means.get("April", 0.0),
            "month_may_mean": month_means.get("May", 0.0),
            "month_june_mean": month_means.get("June", 0.0),
            "dow_min_mean_inr": dow_min_mean,
            "dow_max_mean_inr": dow_max_mean,
            "weekday_mean_inr": weekday_mean,
            "weekend_mean_inr": weekend_mean,
        },
        "tables": {
            "missing_summary": missing_summary,
            "column_audit": column_audit,
            "categorical_overview": categorical_overview,
            "category_stats": bivariate_res.get("category_stats", pd.DataFrame()).head(10).to_dict(orient="records"),
            "fulfilment_stats": bivariate_res.get("fulfilment_stats", pd.DataFrame()).to_dict(orient="records"),
            "state_stats": state_df.to_dict(orient="records"),
            "eta_squared": bivariate_res.get("eta_squared", {}),
        },
        "figures": [
            fig1_path.name,
            fig2_path.name,
            fig3_path.name,
            fig4_path.name,
            fig5_path.name,
            fig6_path.name,
        ],
    }
    save_stage_result("01", stage_data)
    build_report_01()
    build_index()

    logger.info(f"HOÀN THÀNH CHẶNG 01 TRONG {total_duration:.2f}s.")
    return stage_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chặng 01: Khám phá dữ liệu bán hàng (EDA thuần dữ liệu gốc)")
    parser.add_argument("--raw-csv", type=str, default=str(RAW_CSV), help="Đường dẫn tới tệp Amazon Sale Report.csv")
    args = parser.parse_args()
    main(raw_csv_path=args.raw_csv)
