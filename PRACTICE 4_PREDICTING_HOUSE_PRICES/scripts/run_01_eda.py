from datetime import datetime
import logging
from pathlib import Path
import sys
import time

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import (
    RAW_DATA_PATH, IMAGES_DIR, LOGS_DIR, TARGET_NAME, FEATURE_NAMES,
    RANDOM_STATE, save_stage_result, require_files
)
from scripts.logger_utils import setup_logger, timed
from data.scripts.data_preprocessing import load_raw_data, check_data_quality
from data.scripts.eda import compute_eda_summary, generate_eda_figures


def run_eda(extra_handler: logging.Handler = None):
    """Chặng 01: Khám phá dữ liệu, phân tích tương quan và xuất 4 biểu đồ EDA chuẩn."""
    t_start = time.time()
    started_at = datetime.now().isoformat()
    logger, log_file = setup_logger(log_dir=LOGS_DIR, prefix="run_01_eda", extra_handler=extra_handler)

    logger.info("=" * 75)
    logger.info("STAGE 01: KHÁM PHÁ DỮ LIỆU BẤT ĐỘNG SẢN (EXPLORATORY DATA ANALYSIS - EDA)")
    logger.info(f"Tệp nhật ký chặng 1: {log_file.name}")
    logger.info("=" * 75)

    require_files(logger, [RAW_DATA_PATH], hint="Kiểm tra tệp data/raw/boston_housing.csv")
    timings = {}

    with timed(logger, "Nạp dữ liệu thô và kiểm tra chất lượng (Read-Only)") as b1:
        df = load_raw_data(RAW_DATA_PATH)
        quality = check_data_quality(df)
        logger.info(f"Tổng số mẫu: {quality['n_samples']} | Số đặc trưng: {quality['n_features']} | Mục tiêu: {TARGET_NAME}")
        logger.info(f"Giá trị thiếu (Missing): {quality['total_missing']} | Bản ghi trùng lặp: {quality['duplicate_rows']}")
        logger.info(f"Số mẫu bị chặn trần giá (MEDV = 50.0): {quality['capped_medv_50_count']}")
    timings["load_and_quality_sec"] = b1.elapsed

    with timed(logger, "Tính toán thống kê mô tả, IQR Outliers & Tương quan Pearson") as b2:
        eda_summary = compute_eda_summary(df)
        corrs = eda_summary["correlations_with_medv"]
        logger.info("[Tương quan Pearson với giá nhà MEDV]:")
        for feat, val in corrs.items():
            logger.info(f"  - {feat:<10}: {val:+.4f}")
    timings["stats_and_corr_sec"] = b2.elapsed

    with timed(logger, "Trực quan hóa và lưu 4 biểu đồ EDA chuẩn (eda_01..eda_04)") as b3:
        saved_figs = generate_eda_figures(df, IMAGES_DIR)
        fig_names = [p.name for p in saved_figs]
        for fn in fig_names:
            logger.info(f"  -> Đã lưu biểu đồ: {fn}")
    timings["plotting_sec"] = b3.elapsed

    duration = round(time.time() - t_start, 2)
    envelope = save_stage_result("01", {
        "status": "success",
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(),
        "duration_sec": duration,
        "log_file": str(log_file),
        "config": {
            "raw_file": str(RAW_DATA_PATH.name),
            "features": FEATURE_NAMES,
            "target": TARGET_NAME,
            "random_seed": RANDOM_STATE
        },
        "metrics": {
            "total_samples": quality["n_samples"],
            "features_count": quality["n_features"],
            "missing_total": quality["total_missing"],
            "duplicate_rows": quality["duplicate_rows"],
            "capped_medv_50_count": quality["capped_medv_50_count"],
            "medv_mean": eda_summary["target_stats"].get("mean", 0.0),
            "medv_median": eda_summary["target_stats"].get("median", 0.0),
            "medv_std": eda_summary["target_stats"].get("std", 0.0),
            "top_positive_corr_rm": corrs.get("RM", 0.0),
            "top_negative_corr_lstat": corrs.get("LSTAT", 0.0)
        },
        "tables": {
            "numeric_stats": eda_summary["numeric_stats"],
            "correlations_with_medv": corrs
        },
        "figures": fig_names,
        "timings": timings,
        "total_samples": quality["n_samples"],
        "features_count": quality["n_features"],
        "target": TARGET_NAME
    })

    logger.info(f"✔ Đã lưu phong bì kết quả Chặng 01: {envelope.name} ({duration:.2f}s)\n")
    return load_stage_envelope(envelope)


def load_stage_envelope(path: Path) -> dict:
    import json
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main(extra_handler: logging.Handler = None):
    return run_eda(extra_handler=extra_handler)


if __name__ == "__main__":
    run_eda()
