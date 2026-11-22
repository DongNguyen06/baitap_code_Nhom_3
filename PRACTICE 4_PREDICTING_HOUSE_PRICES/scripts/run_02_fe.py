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
    RAW_DATA_PATH, PROCESSED_DIR, CLEAN_CSV, TRAIN_CSV, TEST_CSV,
    TRAIN_TEST_JOBLIB, PREPROCESSOR_JOBLIB, FEATURE_NAMES, TARGET_NAME,
    LOGS_DIR, RANDOM_STATE, TEST_SIZE, save_stage_result, require_files
)
from scripts.feature_engineering import save_processed_arrays
from scripts.logger_utils import setup_logger, timed


def run_feature_engineering(extra_handler: logging.Handler = None):
    """Chặng 02: Làm sạch, chia tách Train/Test 80/20 và chuẩn hóa StandardScaler chống rò rỉ dữ liệu."""
    t_start = time.time()
    started_at = datetime.now().isoformat()
    logger, log_file = setup_logger(log_dir=LOGS_DIR, prefix="run_02_fe", extra_handler=extra_handler)

    logger.info("=" * 75)
    logger.info("STAGE 02: TIỀN XỬ LÝ & CHUẨN HÓA ĐẶC TRƯNG (FEATURE SCALING & ANTI-LEAKAGE)")
    logger.info(f"Tệp nhật ký chặng 2: {log_file.name}")
    logger.info("=" * 75)

    require_files(logger, [RAW_DATA_PATH], hint="Kiểm tra tệp data/raw/boston_housing.csv")
    timings = {}

    with timed(logger, "Làm sạch dữ liệu, chia Train/Test (80/20) và khớp StandardScaler") as b1:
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

        logger.info(f"Tập huấn luyện (X_train): {X_train.shape} | (y_train): {y_train.shape}")
        logger.info(f"Tập kiểm thử   (X_test):  {X_test.shape} | (y_test):  {y_test.shape}")
        logger.info(f"Kỳ vọng sau chuẩn hóa (Train Mean): {train_mean:.4f} | (Train Std): {train_std:.4f}")
        logger.info(f"Biến đổi tập kiểm thử  (Test Mean) : {test_mean:.4f} | (Test Std) : {test_std:.4f}")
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
            "features": FEATURE_NAMES,
            "target": TARGET_NAME
        },
        "metrics": {
            "initial_rows": meta["initial_rows"],
            "cleaned_rows": meta["cleaned_rows"],
            "duplicates_removed": meta["duplicates_removed"],
            "train_samples": meta["train_samples"],
            "test_samples": meta["test_samples"],
            "feature_dim": meta["features"],
            "train_scaled_mean": round(train_mean, 6),
            "train_scaled_std": round(train_std, 6),
            "test_scaled_mean": round(test_mean, 6),
            "test_scaled_std": round(test_std, 6),
            "leakage_protection": True
        },
        "tables": {
            "feature_means_raw": meta["feature_means_raw"],
            "feature_stds_raw": meta["feature_stds_raw"]
        },
        "figures": [],
        "timings": timings,
        "train_samples": meta["train_samples"],
        "test_samples": meta["test_samples"],
        "feature_dim": meta["features"]
    })

    logger.info(f"✔ Đã lưu phong bì kết quả Chặng 02: {envelope.name} ({duration:.2f}s)\n")
    with open(envelope, "r", encoding="utf-8") as f:
        return json.load(f)


def main(extra_handler: logging.Handler = None):
    return run_feature_engineering(extra_handler=extra_handler)


if __name__ == "__main__":
    run_feature_engineering()
