"""
Kịch bản Điều phối: run_04_eval.py
Dự án: Practice 3 — Phân cụm khách hàng bán lẻ (Nhóm 3)
Chặng 4: Đánh giá 3 mô hình gom cụm, lập hồ sơ 5 phân khúc khách hàng & xuất báo cáo HTML.
Đầu ra: docs/images/model_01 -> model_04.png, outputs/stage_04.json, logs/run_04_eval_*.log, docs/report/*.html
"""

import sys
import time
from pathlib import Path
from typing import Dict, Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.common import (
    PROCESSED_CSV,
    SAVED_MODELS_DIR,
    IMAGES_DIR,
    LOGS_DIR,
    REPORTS_DIR,
    RANDOM_SEED,
    to_rel_path,
    require_files,
    save_stage_result,
)
from scripts.logger_utils import setup_logger, timed, log_environment
from scripts.model_evaluation import evaluate_clustering


def main(extra_handler=None, logger=None) -> Dict[str, Any]:
    t_start = time.time()

    if logger is None:
        logger, _ = setup_logger(log_dir=LOGS_DIR, prefix="run_04_eval", extra_handler=extra_handler)

    logger.info("=" * 80)
    logger.info("🚀 BẮT ĐẦU CHẶNG 04: ĐÁNH GIÁ GOM CỤM & LẬP HỒ SƠ PHÂN KHÚC KHÁCH HÀNG")
    logger.info("=" * 80)
    log_environment(logger, seed=RANDOM_SEED)

    require_files(
        PROCESSED_CSV,
        SAVED_MODELS_DIR / "kmeans_model.joblib",
        SAVED_MODELS_DIR / "hierarchical_model.joblib",
        SAVED_MODELS_DIR / "dbscan_model.joblib",
        SAVED_MODELS_DIR / "metadata.json",
    )
    logger.info(f"Đã xác minh đầy đủ dữ liệu sạch và các mô hình tại: {to_rel_path(SAVED_MODELS_DIR)}")

    with timed(logger, f"Đánh giá chỉ số gom cụm, lập hồ sơ phân khúc & xuất 4 đồ thị vào {to_rel_path(IMAGES_DIR)}") as b:
        eval_res = evaluate_clustering(save_figures=True, output_dir=IMAGES_DIR)

    km_m = eval_res["metrics_kmeans"]
    hc_m = eval_res["metrics_hierarchical"]
    db_m = eval_res["metrics_dbscan"]

    logger.info(
        f"  • K-Means Scratch      : K={km_m['n_clusters']} | Silhouette={km_m['silhouette_score']} | "
        f"DBI={km_m['davies_bouldin_index']} | CH={km_m['calinski_harabasz_score']}"
    )
    logger.info(
        f"  • Hierarchical Scratch : K={hc_m['n_clusters']} | Silhouette={hc_m['silhouette_score']} | "
        f"DBI={hc_m['davies_bouldin_index']} | CH={hc_m['calinski_harabasz_score']} | Ngưỡng cắt Dendrogram={eval_res['dendrogram_cut_threshold']:.2f}"
    )
    logger.info(
        f"  • DBSCAN Scratch       : {db_m['n_clusters']} cụm + {db_m['n_noise']} nhiễu | "
        f"Silhouette({db_m['n_valid_samples']} mẫu)={db_m['silhouette_score']} | DBI={db_m['davies_bouldin_index']} | CH={db_m['calinski_harabasz_score']}"
    )
    logger.info(f"  ✔ Đã lập hồ sơ tự động cho {len(eval_res['segment_profile'])} phân khúc khách hàng:")
    for seg in eval_res["segment_profile"]:
        logger.info(
            f"     - Cụm {seg['Cluster']} ({seg['Tên phân khúc (Persona)']}): "
            f"{seg['Số lượng']} khách ({seg['Tỷ lệ (%)']}) | Thu nhập TB={seg['Thu nhập TB (k$)']}k$ | Chi tiêu TB={seg['Chi tiêu TB']}"
        )
    logger.info(f"  ✔ Đã xuất sinh {len(eval_res['saved_figures'])} biểu đồ đánh giá vào: {to_rel_path(IMAGES_DIR)}")

    stage_data = {
        "stage_name": "Stage 04: Model Evaluation & Customer Segmentation Profiling",
        "status": "SUCCESS",
        "elapsed_seconds": round(b.elapsed, 3),
        "best_model_name": eval_res["best_model_name"],
        "optimal_k": eval_res["optimal_k"],
        "dendrogram_cut_threshold": eval_res["dendrogram_cut_threshold"],
        "metrics_kmeans": km_m,
        "metrics_hierarchical": hc_m,
        "metrics_dbscan": db_m,
        "segment_profile": eval_res["segment_profile"],
        "saved_figures": [to_rel_path(p) for p in eval_res["saved_figures"]],
    }
    stage_file = save_stage_result(4, stage_data)
    logger.info(f"  ✔ Đã lưu phong bì kết quả: {to_rel_path(stage_file)}")

    report_path = REPORTS_DIR / "04_model_evaluation_report.html"
    with timed(logger, "Tự động sinh báo cáo HTML Chặng 4 và cập nhật Dashboard/Run-log"):
        try:
            from scripts.report_builder import build_evaluation_report, build_index, build_run_log_page
            report_path = build_evaluation_report()
            build_index()
            build_run_log_page()
            logger.info(f"  ✔ Đã tự động tạo: {to_rel_path(report_path)}")
            logger.info(f"  ✔ Đã cập nhật Dashboard: {to_rel_path(REPORTS_DIR / 'index.html')}")
            logger.info(f"  ✔ Đã cập nhật Nhật ký: {to_rel_path(REPORTS_DIR / 'run_log.html')}")
        except Exception as e:
            logger.warning(f"  Chưa tạo được báo cáo HTML: {e}")

    elapsed = time.time() - t_start
    logger.info("=" * 80)
    logger.info(f"🎉 HOÀN THÀNH CHẶNG 04 THÀNH CÔNG TRONG {elapsed:.2f} GIÂY!")
    logger.info(f"👉 Mở xem báo cáo trực quan tại: {to_rel_path(report_path)}")
    logger.info("=" * 80)

    return stage_data


if __name__ == "__main__":
    main()
