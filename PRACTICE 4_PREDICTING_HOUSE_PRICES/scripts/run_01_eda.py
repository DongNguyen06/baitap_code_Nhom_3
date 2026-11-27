"""
Chặng 01: Khám phá dữ liệu Boston Housing (Read-Only 100%, không nhắc tên mô hình/thuật toán).
Xuất 4 biểu đồ eda_01..04.png và phong bì outputs/stage_01.json.
"""
from datetime import datetime
import json
import logging
from pathlib import Path
import sys
import time

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import (
    IMAGES_DIR,
    LOGS_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RAW_FEATURE_NAMES,
    RAW_TARGET_NAME,
    require_files,
    save_stage_result,
)
from scripts.logger_utils import setup_logger, timed
from data.scripts.data_preprocessing import check_data_quality, load_raw_data
from data.scripts.eda import compute_eda_summary, generate_eda_figures


def run_eda(extra_handler: logging.Handler = None) -> dict:
    """Chặng 01: Khám phá dữ liệu gốc, lập bảng kiểm tra 14 cột, phân tích tương quan và xuất 4 biểu đồ EDA."""
    t_start = time.time()
    started_at = datetime.now().isoformat()
    logger, log_file = setup_logger(log_dir=LOGS_DIR, prefix="run_01_eda", extra_handler=extra_handler)

    logger.info("=" * 80)
    logger.info("STAGE 01: KHÁM PHÁ DỮ LIỆU BẤT ĐỘNG SẢN BOSTON (EXPLORATORY DATA ANALYSIS — READ-ONLY)")
    logger.info(f"Tệp nhật ký chặng 1: {log_file.name}")
    logger.info("=" * 80)

    require_files(logger, [RAW_DATA_PATH], hint="Kiểm tra tệp data/raw/boston_housing.csv")
    timings = {}

    with timed(logger, "Nạp dữ liệu thô và kiểm tra chất lượng 14 cột (Read-Only)") as b1:
        df = load_raw_data(RAW_DATA_PATH)
        quality = check_data_quality(df)
        logger.info(
            f"Tổng số mẫu: {quality['n_samples']} | Cột gốc: {quality['n_columns']} "
            f"(giữ {quality['kept_features_count']} đặc trưng + 1 mục tiêu, loại {quality['dropped_features_count']})"
        )
        logger.info(f"Giá trị thiếu (Missing): {quality['total_missing']} | Bản ghi trùng lặp: {quality['duplicate_rows']}")
        logger.info(f"Số khu vực bị chặn trần giá (MEDV = 50.0): {quality['capped_medv_50_count']}")
    timings["load_and_quality_sec"] = b1.elapsed

    with timed(logger, "Tính thống kê mô tả, ngoại lai IQR, tương quan Pearson & đa cộng tuyến") as b2:
        eda_summary = compute_eda_summary(df)
        corrs = eda_summary["correlations_with_medv"]
        logger.info("[Tương quan Pearson với giá nhà MEDV]:")
        for feat, val in corrs.items():
            logger.info(f"  - {feat:<10}: {val:+.4f}")
        logger.info("[Các cặp đặc trưng đa cộng tuyến mạnh |r| >= 0.7]:")
        for pair in eda_summary["high_corr_pairs"]:
            logger.info(f"  - {pair['col_a']} <-> {pair['col_b']}: {pair['corr']:+.4f}")
    timings["stats_and_corr_sec"] = b2.elapsed

    with timed(logger, "Trực quan hóa và lưu 4 biểu đồ EDA chuẩn (eda_01..eda_04)") as b3:
        saved_figs = generate_eda_figures(df, IMAGES_DIR)
        fig_names = [p.name for p in saved_figs]
        for fn in fig_names:
            logger.info(f"  -> Đã lưu biểu đồ: {fn}")
    timings["plotting_sec"] = b3.elapsed

    t_stats = eda_summary["target_stats"]
    duration = round(time.time() - t_start, 2)
    envelope = save_stage_result("01", {
        "status": "success",
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(),
        "duration_sec": duration,
        "log_file": str(log_file),
        "config": {
            "raw_file": str(RAW_DATA_PATH.name),
            "raw_features": RAW_FEATURE_NAMES,
            "target": RAW_TARGET_NAME,
            "random_seed": RANDOM_STATE,
        },
        "metrics": {
            "total_samples": quality["n_samples"],
            "raw_columns_count": quality["n_columns"],
            "features_count": quality["n_features"],
            "kept_features_count": quality["kept_features_count"],
            "dropped_features_count": quality["dropped_features_count"],
            "missing_total": quality["total_missing"],
            "duplicate_rows": quality["duplicate_rows"],
            "capped_medv_50_count": eda_summary["capped_medv_50_count"],
            "capped_medv_50_ratio": eda_summary["capped_medv_50_ratio"],
            "medv_mean": t_stats.get("mean", 0.0),
            "medv_median": t_stats.get("median", 0.0),
            "medv_std": t_stats.get("std", 0.0),
            "medv_min": t_stats.get("min", 0.0),
            "medv_max": t_stats.get("max", 0.0),
            "medv_q25": t_stats.get("q25", 0.0),
            "medv_q75": t_stats.get("q75", 0.0),
            "medv_iqr": t_stats.get("iqr", 0.0),
            "medv_iqr_upper": t_stats.get("iqr_upper", 0.0),
            "medv_outliers_count": t_stats.get("outliers_count", 0),
            "medv_outliers_ratio": t_stats.get("outliers_ratio", 0.0),
            "top_positive_corr_rm": corrs.get("RM", 0.0),
            "top_negative_corr_lstat": corrs.get("LSTAT", 0.0),
            "corr_ptratio": corrs.get("PTRATIO", 0.0),
            "corr_indus": corrs.get("INDUS", 0.0),
            "rad_tax_corr": eda_summary["rad_tax_corr"],
            "rad_medv_corr": eda_summary["rad_medv_corr"],
            "tax_medv_corr": eda_summary["tax_medv_corr"],
            "rad_medv_corr_nocap": eda_summary["rad_medv_corr_nocap"],
            "tax_medv_corr_nocap": eda_summary["tax_medv_corr_nocap"],
        },
        "tables": {
            "column_audit": quality["column_audit"],
            "numeric_stats": eda_summary["numeric_stats"],
            "correlations_with_medv": corrs,
            "high_corr_pairs": eda_summary["high_corr_pairs"],
        },
        "figures": fig_names,
        "timings": timings,
        "total_samples": quality["n_samples"],
        "features_count": quality["n_features"],
        "target": RAW_TARGET_NAME,
    })

    if extra_handler is None:
        import scripts.report_builder as report_builder
        report_builder.build_report_01()
        report_builder.build_run_log_page()
        report_builder.build_index()

    logger.info(f"✔ Đã lưu phong bì kết quả Chặng 01: {envelope.name} ({duration:.2f}s)\n")
    with open(envelope, "r", encoding="utf-8") as f:
        return json.load(f)


def main(extra_handler: logging.Handler = None):
    return run_eda(extra_handler=extra_handler)


if __name__ == "__main__":
    run_eda()
