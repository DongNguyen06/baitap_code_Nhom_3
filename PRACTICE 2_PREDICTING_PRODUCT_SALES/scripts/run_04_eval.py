import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.common import (
    TRAIN_TEST_JOBLIB,
    SAVED_MODELS_DIR,
    IMAGES_DIR,
    LOGS_DIR,
    require_files,
    save_stage_result,
    RANDOM_SEED
)
from scripts.logger_utils import setup_logger, timed, log_environment
from scripts.model_evaluation import (
    evaluate_holdout_test,
    select_best_model,
    extract_feature_importances,
    export_evaluation_artifacts,
    plot_actual_vs_predicted,
    plot_residuals,
    plot_performance_comparison,
    plot_feature_importances
)
import scripts.report_builder as report_builder


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chặng 04: Đánh giá độc lập trên tập Test, chọn mô hình tốt nhất tự động và xuất hiện vật."
    )
    parser.add_argument(
        "--quick", "-q", action="store_true",
        help="Chạy nhanh kiểm tra luồng trên 2.000 mẫu Test."
    )
    return parser.parse_args()


def run_stage_04(quick_mode: bool = False, extra_handler=None):
    start_total = time.time()

    logger, log_path = setup_logger(log_dir=LOGS_DIR, prefix="run_04_eval", extra_handler=extra_handler)
    logger.info("=" * 80)
    logger.info("BẮT ĐẦU CHẶNG 04: ĐÁNH GIÁ ĐỘC LẬP TRÊN TẬP KIỂM TRA (TEST SET)")
    logger.info("=" * 80)
    log_environment(logger, seed=RANDOM_SEED)

    model_paths = {
        "Linear Regression": SAVED_MODELS_DIR / "linear_regression.joblib",
        "Decision Tree Regressor": SAVED_MODELS_DIR / "decision_tree.joblib",
        "Random Forest Regressor": SAVED_MODELS_DIR / "random_forest.joblib"
    }

    require_files(
        logger,
        [TRAIN_TEST_JOBLIB] + list(model_paths.values()),
        hint="Hãy chạy 'python scripts/run_03_train.py' trước."
    )

    with timed(logger, "Nạp tập Test từ train_test_data.joblib"):
        splits = joblib.load(TRAIN_TEST_JOBLIB)
        X_test = splits["X_test"]
        y_test_log = splits["y_test"]
        y_test_raw = splits["y_test_raw"]

    if quick_mode and len(X_test) > 2000:
        sample_idx = X_test.sample(n=2000, random_state=RANDOM_SEED).index
        X_test = X_test.loc[sample_idx]
        y_test_log = y_test_log.loc[sample_idx]
        y_test_raw = pd.Series(y_test_raw, index=splits["X_test"].index).loc[sample_idx].to_numpy(dtype=np.float64)

    logger.info(f"  ✓ Tập Test: {len(X_test):,} mẫu ({X_test.shape[1]} đặc trưng đầu vào).")

    with timed(logger, "Nạp 3 mô hình Scratch đã huấn luyện"):
        pipelines = {name: joblib.load(m_path) for name, m_path in model_paths.items()}

    # 1. Đánh giá 5 độ đo hồi quy trên thang đo tiền thật (INR)
    with timed(logger, f"Đánh giá 3 mô hình trên {len(X_test):,} mẫu Test (đơn vị INR)"):
        eval_df = evaluate_holdout_test(pipelines, X_test, y_test_log, y_test_raw)

    logger.info("\n--- BẢNG SO SÁNH 3 MÔ HÌNH TRÊN TẬP TEST (THANG INR) ---")
    for line in eval_df.to_string(index=False).split("\n"):
        logger.info(line)

    # 2. Chọn mô hình tốt nhất tự động theo R2 cao nhất (ưu tiên RMSE thấp nhất nếu hòa)
    best_row = select_best_model(eval_df)
    best_model_name = str(best_row["Mô hình"])
    best_pipe = pipelines[best_model_name]
    logger.info(f"  ✓ Mô hình tốt nhất (chọn tự động theo R2): {best_model_name} (R2 = {best_row['R2']:.4f}).")

    # 3. Đo tốc độ dự đoán của mô hình tốt nhất
    with timed(logger, f"Đo tốc độ dự đoán của {best_model_name}"):
        n_sample_latency = min(1000, len(X_test))
        t0 = time.time()
        _ = best_pipe.predict(X_test.iloc[:n_sample_latency])
        latency_per_sample_ms = round(((time.time() - t0) / n_sample_latency) * 1000, 3)
    logger.info(f"  ✓ Tốc độ dự đoán: {latency_per_sample_ms:.3f} ms / đơn hàng.")

    # 4. Trích xuất Top 15 đặc trưng và xuất best_model.joblib + metadata.json
    top_15_feats = extract_feature_importances(best_pipe, top_n=15)
    meta_path = export_evaluation_artifacts(
        model_name=best_model_name,
        best_pipeline=best_pipe,
        metrics_dict=best_row.to_dict(),
        top_features=top_15_feats,
        output_dir=SAVED_MODELS_DIR,
        models_comparison=eval_df
    )
    logger.info(f"  ✓ Đã lưu best_model.joblib và {meta_path.name}.")

    # 5. Vẽ và lưu 4 biểu đồ đánh giá vào docs/images/
    with timed(logger, "Vẽ và lưu 4 biểu đồ đánh giá vào docs/images/"):
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        y_pred_log = best_pipe.predict(X_test)
        y_pred_raw = np.clip(np.expm1(np.clip(y_pred_log, -10.0, 15.0)), 0.0, None)

        fig1_path = IMAGES_DIR / "model_01_actual_vs_predicted.png"
        fig2_path = IMAGES_DIR / "model_02_residuals.png"
        fig3_path = IMAGES_DIR / "model_03_performance_comparison.png"
        fig4_path = IMAGES_DIR / "model_04_feature_importances.png"

        plot_actual_vs_predicted(y_test_raw, y_pred_raw, model_name=best_model_name, save_path=fig1_path, max_points=1500)
        plot_residuals(y_test_raw, y_pred_raw, model_name=best_model_name, save_path=fig2_path, max_points=1500)
        plot_performance_comparison(eval_df, save_path=fig3_path)
        plot_feature_importances(top_15_feats, save_path=fig4_path, top_n=15, model_name=best_model_name)

    total_duration = round(time.time() - start_total, 2)

    stage_data = {
        "stage": "04",
        "status": "success",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "duration_sec": total_duration,
        "log_file": Path(str(log_path)).name if log_path else "",
        "metrics": {
            "test_samples": len(X_test),
            "best_model_name": best_model_name,
            "best_r2": round(float(best_row["R2"]), 4),
            "best_rmse_inr": round(float(best_row["RMSE (INR)"]), 2),
            "best_mae_inr": round(float(best_row["MAE (INR)"]), 2),
            "best_mse": round(float(best_row["MSE"]), 2),
            "best_mape_pct": round(float(best_row["MAPE (%)"]), 2),
            "inference_speed_ms": latency_per_sample_ms
        },
        "tables": {
            "test_results": eval_df.to_dict(orient="records"),
            "top_15_features": top_15_feats.to_dict(orient="records")
        },
        "figures": [
            fig1_path.name,
            fig2_path.name,
            fig3_path.name,
            fig4_path.name
        ]
    }
    save_stage_result("04", stage_data)

    try:
        report_builder.build_report_04()
        report_builder.build_run_log_page()
        report_builder.build_index()
    except Exception as e:
        logger.warning(f"Cảnh báo cập nhật HTML: {e}")

    logger.info(f"HOÀN THÀNH CHẶNG 04 TRONG {total_duration:.2f}s.")
    return stage_data


if __name__ == "__main__":
    args = parse_args()
    run_stage_04(quick_mode=args.quick)
