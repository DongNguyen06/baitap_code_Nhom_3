"""
Bộ điều phối toàn diện (End-to-End Pipeline) cho Practice 4 — Nhóm 3 (UTH).
Thực thi tuần tự 4 chặng, xuất 5 tệp log độc lập (4 chặng + 1 tổng hợp) và biên dịch 6 trang HTML.
"""
from datetime import datetime
from pathlib import Path
import sys
import time

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import LOGS_DIR
from scripts.logger_utils import setup_logger, timed
import scripts.run_01_eda as stage_01
import scripts.run_02_fe as stage_02
import scripts.run_03_train as stage_03
import scripts.run_04_eval as stage_04
import scripts.report_builder as report_builder


def run_full_pipeline() -> dict:
    """Thực thi trọn bộ 4 chặng (EDA -> FE -> PyTorch MLP & Scratch CV/Tuning -> Test Eval) và build 6 trang HTML."""
    start_total = time.time()

    master_logger, master_log_file = setup_logger(log_dir=LOGS_DIR, prefix="run_pipeline")
    pipeline_handler = getattr(master_logger, "file_handler", None)

    master_logger.info("=" * 85)
    master_logger.info("   KHỞI ĐỘNG QUY TRÌNH HỌC MÁY TOÀN DIỆN (END-TO-END PIPELINE) — NHÓM 3 (UTH)")
    master_logger.info("   ĐỀ TÀI: DỰ BÁO GIÁ NHÀ BOSTON — MLP PYTORCH & 3 MÔ HÌNH SCRATCH (PRACTICE 4)")
    master_logger.info(f"   Thời điểm khởi động : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    master_logger.info(f"   Tệp nhật ký tổng hợp: {master_log_file.name}")
    master_logger.info("=" * 85)

    timings = {}
    stage_logs = []

    # CHẶNG 1: EDA (Read-Only)
    master_logger.info("\n>>> [CHẶNG 1/4] KHÁM PHÁ DỮ LIỆU & PHÂN TÍCH TƯƠNG QUAN (EDA)...")
    with timed(master_logger, "Thực thi Chặng 01 (EDA Read-Only)"):
        t0 = time.time()
        res_01 = stage_01.run_eda(extra_handler=pipeline_handler)
        timings["stage_01_sec"] = round(time.time() - t0, 2)
        stage_logs.append(res_01["log_file"])

    # CHẶNG 2: FEATURE ENGINEERING & SCALING
    master_logger.info("\n>>> [CHẶNG 2/4] LÀM SẠCH, ĐỔI TÊN CỘT & CHUẨN HÓA ĐẶC TRƯNG...")
    with timed(master_logger, "Thực thi Chặng 02 (Lọc chặn trần, bỏ RAD, đổi tên & Anti-Leakage Split)"):
        t0 = time.time()
        res_02 = stage_02.run_feature_engineering(extra_handler=pipeline_handler)
        timings["stage_02_sec"] = round(time.time() - t0, 2)
        stage_logs.append(res_02["log_file"])

    # CHẶNG 3: MODEL TRAINING (PyTorch MLP & 3 Scratch + 5-Fold CV + GridSearchCV)
    master_logger.info("\n>>> [CHẶNG 3/4] HUẤN LUYỆN, 5-FOLD CV & TÌM SIÊU THAM SỐ (MLP PYTORCH + 3 SCRATCH)...")
    with timed(master_logger, "Thực thi Chặng 03 (5-Fold CV 5 độ đo + GridSearchCV 4 mô hình)"):
        t0 = time.time()
        res_03 = stage_03.run_training(cv_splits=5, extra_handler=pipeline_handler)
        timings["stage_03_sec"] = round(time.time() - t0, 2)
        stage_logs.append(res_03["log_file"])

    # CHẶNG 4: MODEL EVALUATION (Hold-out Test Set)
    master_logger.info("\n>>> [CHẶNG 4/4] ĐÁNH GIÁ ĐỘC LẬP 5 ĐỘ ĐO TRÊN TẬP TEST...")
    with timed(master_logger, "Thực thi Chặng 04 (Đánh giá 4 mô hình trên tập Test & đóng gói metadata)"):
        t0 = time.time()
        res_04 = stage_04.run_evaluation(extra_handler=pipeline_handler)
        timings["stage_04_sec"] = round(time.time() - t0, 2)
        stage_logs.append(res_04["log_file"])

    total_time = round(time.time() - start_total, 2)
    master_logger.info("\n" + "=" * 85)
    master_logger.info(f"TOÀN BỘ QUY TRÌNH HỌC MÁY ĐÃ HOÀN TẤT TRONG {total_time:.2f} GIÂY!")
    master_logger.info("=" * 85)
    master_logger.info(f"  • Chặng 01 (Khám phá dữ liệu EDA)          : {timings.get('stage_01_sec', 0)}s")
    master_logger.info(f"  • Chặng 02 (Làm sạch & Chuẩn hóa)          : {timings.get('stage_02_sec', 0)}s")
    master_logger.info(f"  • Chặng 03 (Huấn luyện PyTorch & Tuning)   : {timings.get('stage_03_sec', 0)}s")
    master_logger.info(f"  • Chặng 04 (Đánh giá 4 mô hình tập Test)   : {timings.get('stage_04_sec', 0)}s")

    master_logger.info("\n" + "-" * 85)
    master_logger.info("DANH MỤC 5 TỆP NHẬT KÝ ĐƯỢC XUẤT RA (4 CHẶNG + 1 TỔNG HỢP):")
    master_logger.info("-" * 85)
    for idx, lf in enumerate(stage_logs, start=1):
        p = Path(lf)
        master_logger.info(f"  [{idx}/5] Chặng 0{idx}: {p.name} ({p.stat().st_size} bytes)")
    master_logger.info(f"  [5/5] Tổng hợp  : {master_log_file.name}")
    master_logger.info("-" * 85)

    # BIÊN DỊCH BỘ 6 TRANG BÁO CÁO HTML TRONG docs/report/
    master_logger.info("\n>>> [BÁO CÁO] BIÊN DỊCH BỘ 6 TRANG BÁO CÁO HTML TRONG docs/report/...")
    with timed(master_logger, "Sinh bộ 6 tệp báo cáo HTML trong docs/report/"):
        reports = report_builder.build_all()
        for _, p in reports.items():
            master_logger.info(f"  ✓ Đã xuất: docs/report/{p.name}")

    return {
        "status": "success",
        "total_duration_sec": total_time,
        "timings": timings,
        "master_log": str(master_log_file),
        "stage_logs": stage_logs,
        "reports": {k: str(v) for k, v in reports.items()},
    }


if __name__ == "__main__":
    run_full_pipeline()
