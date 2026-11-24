"""
Kịch bản Điều phối: run_03_train.py
Dự án: Practice 3 — Phân cụm khách hàng bán lẻ (Nhóm 3)
Chặng 3: Huấn luyện 3 mô hình gom cụm Scratch & thử nghiệm tham số trên đủ 3 độ đo (Sil, DBI, CH).
Đầu ra: models/saved_models/*.joblib, metadata.json, outputs/stage_03.json, logs/run_03_train_*.log, docs/report/03_model_training_report.html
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
    LOGS_DIR,
    SAVED_MODELS_DIR,
    REPORTS_DIR,
    RANDOM_SEED,
    to_rel_path,
    require_files,
    save_stage_result,
)
from scripts.logger_utils import setup_logger, timed, log_environment
from scripts.model_training import train_all_models


def main(extra_handler=None, logger=None) -> Dict[str, Any]:
    t_start = time.time()

    if logger is None:
        logger, _ = setup_logger(log_dir=LOGS_DIR, prefix="run_03_train", extra_handler=extra_handler)

    logger.info("=" * 80)
    logger.info("🚀 BẮT ĐẦU CHẶNG 03: HUẤN LUYỆN BỘ 3 MÔ HÌNH GOM CỤM SCRATCH & THỬ NGHIỆM THAM SỐ")
    logger.info("=" * 80)
    log_environment(logger, seed=RANDOM_SEED)

    require_files(PROCESSED_CSV)
    logger.info(f"Đã xác minh nguồn dữ liệu đã xử lý: {to_rel_path(PROCESSED_CSV)}")

    with timed(logger, "Huấn luyện 3 mô hình Scratch, quét K=2..10, thử linkage, lưới DBSCAN & khảo sát 2D/3D/4D") as b:
        results = train_all_models(save_models=True)

    comp = results["comparison"]
    optimal_k = results["optimal_k"]
    best_name = results["best_model_name"]
    km_info = comp["kmeans"]
    hc_info = comp["hierarchical"]
    db_info = comp["dbscan"]
    ablation = results.get("feature_ablation", {})
    k_search = results.get("kmeans_k_search", [])
    hc_search = results.get("hierarchical_linkage_search", [])
    db_top = results.get("dbscan_tuning_top", [])

    # 1. Khảo sát chọn lọc không gian đặc trưng (2D / 3D / 4D) trên cả 3 mô hình x 3 độ đo
    logger.info("=" * 80)
    logger.info("   📊 KHẢO SÁT KHÔNG GIAN ĐẶC TRƯNG 2D / 3D / 4D (CẢ 3 MÔ HÌNH × 3 ĐỘ ĐO)")
    logger.info("=" * 80)
    best_space_code = next((c for c, v in ablation.items() if v.get("is_best")), "2d")
    for code, info in ablation.items():
        star = " 🏆" if info.get("is_best") else ""
        km_s, hc_s, db_s = info["kmeans"], info["hierarchical"], info["dbscan"]
        logger.info(f"  • {info['label']}{star}")
        logger.info(f"      - K-Means (K={optimal_k})      : Sil={km_s['silhouette']:.4f} | DBI={km_s['davies_bouldin']:.4f} | CH={km_s['calinski_harabasz']:.2f}")
        logger.info(f"      - Hierarchical (K={optimal_k}) : Sil={hc_s['silhouette']:.4f} | DBI={hc_s['davies_bouldin']:.4f} | CH={hc_s['calinski_harabasz']:.2f}")
        logger.info(
            f"      - DBSCAN (eps={db_s['eps']}, ms={db_s['min_samples']}): {db_s['n_clusters']} cụm + {db_s['n_noise']} nhiễu | "
            f"Sil={db_s['silhouette']:.4f} | DBI={db_s['davies_bouldin']:.4f} | CH={db_s['calinski_harabasz']:.2f}"
        )
    logger.info(f"  ➔ KẾT LUẬN: Không gian {best_space_code.upper()} tốt nhất đồng loạt trên cả 3 mô hình & 3 độ đo.")
    logger.info("=" * 80)

    # 2. Thử nghiệm phép liên kết Hierarchical
    logger.info("   🌳 THỬ NGHIỆM 3 PHÉP LIÊN KẾT HIERARCHICAL (WARD / COMPLETE / AVERAGE)")
    for row in hc_search:
        mark = " 🏆" if row["linkage"] == hc_info["linkage"] else ""
        logger.info(
            f"  • linkage={row['linkage']:<8} | Silhouette={row['silhouette']:.4f} | "
            f"DBI={row['davies_bouldin']:.4f} | CH={row['calinski_harabasz']:.2f}{mark}"
        )
    logger.info("=" * 80)

    # 3. Hiệu năng bộ 3 mô hình trên không gian 2D
    logger.info("   🤖 HIỆU NĂNG BỘ 3 MÔ HÌNH PHÂN CỤM SCRATCH TRÊN KHÔNG GIAN 2D")
    logger.info("=" * 80)
    logger.info(
        f"  • K-Means Scratch      : K={km_info['n_clusters']} | Silhouette={km_info['silhouette_score']} | "
        f"DBI={km_info['davies_bouldin_index']} | CH={km_info['calinski_harabasz_score']} | WCSS={km_info['inertia']}"
    )
    logger.info(
        f"  • Hierarchical Scratch : K={hc_info['n_clusters']} ({hc_info['linkage']}) | Silhouette={hc_info['silhouette_score']} | "
        f"DBI={hc_info['davies_bouldin_index']} | CH={hc_info['calinski_harabasz_score']}"
    )
    logger.info(
        f"  • DBSCAN Scratch       : eps={db_info['eps']}, min_samples={db_info['min_samples']} | "
        f"{db_info['n_clusters']} cụm + {db_info['n_noise']} nhiễu | Silhouette({db_info['n_valid_samples']} mẫu)={db_info['silhouette_score']}"
    )
    logger.info(f"  🏆 Quán quân (đủ 200 mẫu): {comp[best_name]['name']} (Silhouette={comp[best_name]['silhouette_score']})")
    logger.info("=" * 80)

    saved_artifacts = sorted(
        p.name for p in SAVED_MODELS_DIR.iterdir()
        if p.is_file() and not p.name.startswith(".")
    )
    logger.info(f"  ✔ Đã lưu {len(saved_artifacts)} hiện vật mô hình vào: {to_rel_path(SAVED_MODELS_DIR)} ({', '.join(saved_artifacts)})")

    clean_comp = {m: {k: v for k, v in data.items() if k != "labels"} for m, data in comp.items()}
    stage_data = {
        "stage_name": "Stage 03: Model Training (K-Means, Hierarchical, DBSCAN)",
        "status": "SUCCESS",
        "elapsed_seconds": round(b.elapsed, 3),
        "optimal_k": optimal_k,
        "best_model_name": best_name,
        "saved_artifacts_count": len(saved_artifacts),
        "saved_artifacts": saved_artifacts,
        "feature_ablation": ablation,
        "kmeans_k_search": k_search,
        "hierarchical_linkage_search": hc_search,
        "dbscan_tuning_top": db_top,
        "models_summary": clean_comp,
        "elbow": {str(k): round(v, 2) for k, v in results["elbow"].items()},
        "silhouette_by_k": {str(k): round(v, 4) for k, v in results["silhouette_by_k"].items()},
        "saved_models_dir": to_rel_path(SAVED_MODELS_DIR),
    }
    stage_file = save_stage_result(3, stage_data)
    logger.info(f"  ✔ Đã lưu phong bì kết quả: {to_rel_path(stage_file)}")

    report_path = REPORTS_DIR / "03_model_training_report.html"
    with timed(logger, "Tự động sinh báo cáo HTML Chặng 3 và cập nhật index.html"):
        try:
            from scripts.report_builder import build_training_report, build_index
            report_path = build_training_report()
            build_index()
            logger.info(f"  ✔ Đã tự động tạo: {to_rel_path(report_path)}")
            logger.info(f"  ✔ Đã cập nhật bảng trạng thái: {to_rel_path(REPORTS_DIR / 'index.html')}")
        except Exception as e:
            logger.warning(f"  Chưa tạo được báo cáo HTML: {e}")

    elapsed = time.time() - t_start
    logger.info("=" * 80)
    logger.info(f"🎉 HOÀN THÀNH CHẶNG 03 THÀNH CÔNG TRONG {elapsed:.2f} GIÂY!")
    logger.info(f"👉 Mở xem báo cáo trực quan tại: {to_rel_path(report_path)}")
    logger.info("=" * 80)

    return stage_data


if __name__ == "__main__":
    main()
