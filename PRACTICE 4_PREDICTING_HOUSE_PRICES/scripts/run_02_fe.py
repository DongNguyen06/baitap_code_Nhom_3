"""
Chặng 02: Lọc 16 mẫu chặn trần MEDV = 50.0, bỏ cột RAD, đổi tên tiếng Anh dễ đọc,
chia Train/Test 80/20 độc lập và chuẩn hóa StandardScaler chống rò rỉ dữ liệu.
"""
from datetime import datetime
import json
import logging
from pathlib import Path
import sys
import time
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import (
    CLEAN_CSV,
    DROPPED_RAW_FEATURES,
    FEATURE_NAMES,
    LOGS_DIR,
    PREPROCESSOR_JOBLIB,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_NAME,
    TEST_CSV,
    TEST_SIZE,
    TRAIN_CSV,
    TRAIN_TEST_JOBLIB,
    require_files,
    save_stage_result,
)
from scripts.feature_engineering import save_processed_arrays
from scripts.logger_utils import setup_logger, timed


def run_feature_engineering(extra_handler: logging.Handler = None) -> dict:
    """Chặng 02: Làm sạch, đổi tên cột tiếng Anh, chia Train/Test 80/20 và chuẩn hóa StandardScaler."""
    t_start = time.time()
    started_at = datetime.now().isoformat()
    logger, log_file = setup_logger(log_dir=LOGS_DIR, prefix="run_02_fe", extra_handler=extra_handler)

    logger.info("=" * 80)
    logger.info("STAGE 02: LÀM SẠCH, ĐỔI TÊN CỘT & CHUẨN HÓA ĐẶC TRƯNG (ANTI-DATA LEAKAGE)")
    logger.info(f"Tệp nhật ký chặng 2: {log_file.name}")
    logger.info("=" * 80)

    require_files(logger, [RAW_DATA_PATH], hint="Kiểm tra tệp data/raw/boston_housing.csv")
    timings = {}

    with timed(logger, "Lọc MEDV < 50.0, bỏ RAD, đổi tên tiếng Anh, chia 80/20 & khớp StandardScaler") as b1:
        meta = save_processed_arrays()
    timings["preprocess_and_save_sec"] = b1.elapsed

    with timed(logger, "Kiểm chứng hiện vật trong data/processed/ và models/saved_models/") as b2:
        X_train = np.load(PROCESSED_DIR / "X_train_scaled.npy")
        X_test = np.load(PROCESSED_DIR / "X_test_scaled.npy")
        y_train = np.load(PROCESSED_DIR / "y_train.npy")
        y_test = np.load(PROCESSED_DIR / "y_test.npy")

        train_mean = float(X_train.mean())
        train_std = float(X_train.std())
        test_mean = float(X_test.mean())
        test_std = float(X_test.std())

        logger.info(
            f"Dữ liệu sạch: {meta['cleaned_rows']}/{meta['initial_rows']} mẫu "
            f"(lọc {meta['capped_removed']} mẫu chặn trần MEDV=50.0, bỏ cột {meta['dropped_columns']})"
        )
        logger.info(f"Tập Train (80%): {X_train.shape} | Giá TB: ${meta['train_target_mean']:.2f}k | Overlap Test: {meta['overlap_count']}")
        logger.info(f"Tập Test  (20%): {X_test.shape} | Giá TB: ${meta['test_target_mean']:.2f}k")
        logger.info(f"Sau StandardScaler -> Train Mean={train_mean:.4f}, Std={train_std:.4f} | Test Mean={test_mean:.4f}, Std={test_std:.4f}")
        logger.info(f"Đã xuất: {CLEAN_CSV.name}, {TRAIN_CSV.name}, {TEST_CSV.name}, {TRAIN_TEST_JOBLIB.name}, {PREPROCESSOR_JOBLIB.name}")
    timings["verification_sec"] = b2.elapsed

    duration = round(time.time() - t_start, 2)
    envelope = save_stage_result("02", {
        "status": "success",
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(),
        "duration_sec": duration,
        "log_file": str(log_file),
        "config": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "scaler": "StandardScaler",
            "dropped_columns": DROPPED_RAW_FEATURES,
            "features": FEATURE_NAMES,
            "target": TARGET_NAME,
        },
        "metrics": {
            "initial_rows": meta["initial_rows"],
            "duplicates_removed": meta["duplicates_removed"],
            "capped_removed": meta["capped_removed"],
            "cleaned_rows": meta["cleaned_rows"],
            "train_samples": meta["train_samples"],
            "test_samples": meta["test_samples"],
            "overlap_count": meta["overlap_count"],
            "feature_dim": meta["features"],
            "train_target_mean": meta["train_target_mean"],
            "test_target_mean": meta["test_target_mean"],
            "train_scaled_mean": round(train_mean, 6),
            "train_scaled_std": round(train_std, 6),
            "test_scaled_mean": round(test_mean, 6),
            "test_scaled_std": round(test_std, 6),
            "leakage_protection": True,
        },
        "tables": {
            "cleaning_steps": meta["cleaning_steps"],
            "column_mapping_table": meta["column_mapping_table"],
            "scaling_table": meta["scaling_table"],
            "feature_means_raw": meta["feature_means_raw"],
            "feature_stds_raw": meta["feature_stds_raw"],
        },
        "figures": [],
        "timings": timings,
        "train_samples": meta["train_samples"],
        "test_samples": meta["test_samples"],
        "feature_dim": meta["features"],
    })

    if extra_handler is None:
        import scripts.report_builder as report_builder
        report_builder.build_report_02()
        report_builder.build_run_log_page()
        report_builder.build_index()

    logger.info(f"✔ Đã lưu phong bì kết quả Chặng 02: {envelope.name} ({duration:.2f}s)\n")
    with open(envelope, "r", encoding="utf-8") as f:
        return json.load(f)


def main(extra_handler: logging.Handler = None):
    return run_feature_engineering(extra_handler=extra_handler)


if __name__ == "__main__":
    run_feature_engineering()
