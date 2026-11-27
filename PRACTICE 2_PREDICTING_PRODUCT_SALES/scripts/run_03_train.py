import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
import joblib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.common import (
    RANDOM_SEED,
    TRAIN_TEST_JOBLIB,
    PREPROCESSOR_JOBLIB,
    SAVED_MODELS_DIR,
    LOGS_DIR,
    require_files,
    save_stage_result,
)
from scripts.logger_utils import setup_logger, timed, log_environment
from scripts.model_training import (
    DEFAULT_GRID_SUBSAMPLE,
    create_scratch_models,
    build_training_pipelines,
    evaluate_cv_models,
    tune_grid_search,
)
import scripts.report_builder as report_builder


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chặng 03: Huấn luyện 3 mô hình hồi quy Scratch, 5-Fold CV và tinh chỉnh GridSearchCV."
    )
    parser.add_argument(
        "--quick", "-q", action="store_true",
        help="Chạy nhanh kiểm tra luồng (CV 2-Fold, mẫu con 2.000 đơn)."
    )
    return parser.parse_args()


def run_stage_03(quick_mode: bool = False, extra_handler=None):
    start_total = time.time()

    logger, log_path = setup_logger(log_dir=LOGS_DIR, prefix="run_03_train", extra_handler=extra_handler)
    logger.info("=" * 80)
    logger.info("BẮT ĐẦU CHẶNG 03: HUẤN LUYỆN 3 MÔ HÌNH SCRATCH & KIỂM ĐỊNH CHÉO")
    logger.info(f"Chế độ: {'Quick Mode (2.000 mẫu)' if quick_mode else 'Đầy đủ (100% tập Train)'}")
    logger.info("=" * 80)
    log_environment(logger)

    require_files(
        logger,
        [PREPROCESSOR_JOBLIB, TRAIN_TEST_JOBLIB],
        hint="Hãy chạy 'python scripts/run_02_fe.py' trước."
    )

    with timed(logger, "Nạp preprocessor.joblib và train_test_data.joblib"):
        splits = joblib.load(TRAIN_TEST_JOBLIB)
        preprocessor = joblib.load(PREPROCESSOR_JOBLIB)
        X_train = splits["X_train"]
        y_train = splits["y_train"]
    logger.info(f"  ✓ Tập Train: {len(X_train):,} mẫu ({X_train.shape[1]} đặc trưng đầu vào).")

    with timed(logger, "Khởi tạo 3 mô hình Scratch và đóng gói Pipeline"):
        models = create_scratch_models()
        pipelines = build_training_pipelines(preprocessor, models=models)

    # 1. Kiểm định chéo K-Fold CV (đủ 5 độ đo trên đơn vị tiền INR)
    cv_splits = 2 if quick_mode else 5
    cv_sample = 2000 if quick_mode else None
    eval_samples = cv_sample if cv_sample else len(X_train)

    with timed(logger, f"Đánh giá {cv_splits}-Fold CV trên {eval_samples:,} mẫu Train (5 độ đo INR)"):
        cv_df = evaluate_cv_models(
            pipelines,
            X_train=X_train,
            y_train=y_train,
            cv=cv_splits,
            sample_size=cv_sample,
            random_state=RANDOM_SEED,
            logger=logger
        )

    logger.info("\n--- BẢNG KẾT QUẢ CROSS VALIDATION (5 ĐỘ ĐO THEO ĐƠN VỊ INR) ---")
    for line in cv_df.to_string(index=False).split("\n"):
        logger.info(line)

    # 2. Tinh chỉnh siêu tham số GridSearchCV trên mẫu đại diện rồi huấn luyện trên 100% Train
    grid_cv = 2 if quick_mode else 3
    grid_subsample = 2000 if quick_mode else DEFAULT_GRID_SUBSAMPLE
    tune_samples = min(grid_subsample, len(X_train))

    with timed(logger, f"Tinh chỉnh GridSearchCV ({grid_cv}-Fold trên {tune_samples:,} mẫu), chấm lại {cv_splits}-Fold CV & huấn luyện 100% Train"):
        _, gs_summary = tune_grid_search(
            pipelines,
            X_train=X_train,
            y_train=y_train,
            cv=grid_cv,
            subsample_size=grid_subsample,
            random_state=RANDOM_SEED,
            models_dir=SAVED_MODELS_DIR,
            return_summary=True,
            eval_cv=cv_splits,
            eval_sample_size=cv_sample,
            logger=logger
        )

    logger.info("\n--- BẢNG KẾT QUẢ TINH CHỈNH SIÊU THAM SỐ (GRIDSEARCHCV) ---")
    for line in gs_summary.to_string(index=False).split("\n"):
        logger.info(line)

    # Chọn mô hình có Best CV R2 (INR) cao nhất theo giá trị số thực
    best_row = gs_summary.sort_values(by="Best CV R2", ascending=False).iloc[0]
    best_cv_model = str(best_row["Mô hình"])
    best_cv_r2 = round(float(best_row["Best CV R2"]), 4)
    total_duration = round(time.time() - start_total, 2)

    stage_data = {
        "stage": "03",
        "status": "success",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "duration_sec": total_duration,
        "log_file": Path(str(log_path)).name if log_path else "",
        "metrics": {
            "models_count": len(pipelines),
            "cv_splits": cv_splits,
            "cv_target_scale": "INR (đổi ngược expm1)",
            "train_samples_used": eval_samples,
            "grid_search_samples": tune_samples,
            "best_cv_model": best_cv_model,
            "best_cv_r2": best_cv_r2
        },
        "tables": {
            "cv_summary": cv_df.to_dict(orient="records"),
            "grid_search_summary": gs_summary.to_dict(orient="records")
        }
    }
    save_stage_result("03", stage_data)

    try:
        report_builder.build_report_03()
        report_builder.build_index()
        report_builder.build_run_log_page()
    except Exception as e:
        logger.warning(f"Cảnh báo cập nhật HTML: {e}")

    logger.info(f"HOÀN THÀNH CHẶNG 03 TRONG {total_duration:.2f}s.")
    return stage_data


if __name__ == "__main__":
    args = parse_args()
    run_stage_03(quick_mode=args.quick)
