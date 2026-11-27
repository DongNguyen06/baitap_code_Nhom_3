import sys
import time
import argparse
from pathlib import Path
from datetime import datetime
import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.common import (
    RAW_CSV,
    CLEAN_CSV,
    TRAIN_TEST_JOBLIB,
    PREPROCESSOR_JOBLIB,
    PROCESSED_DIR,
    LOGS_DIR,
    RANDOM_SEED,
    require_files,
    save_stage_result
)
from scripts.logger_utils import setup_logger, timed, log_environment
from scripts.feature_engineering import (
    NUMERIC_COLS,
    CATEGORICAL_COLS,
    clean_raw_sales_data,
    extract_domain_features,
    detect_collinear_features,
    split_train_test,
    build_column_transformer,
    export_train_test_csv
)
from scripts.report_builder import build_report_02, build_index


def main(raw_csv_path: str = None, clean_csv_path: str = None, extra_handler=None, logger=None) -> dict:
    """
    Chặng 02: Làm sạch dữ liệu (lọc bỏ 15 cột không có tác dụng, giữ 9 cột sạch), tạo 7 đặc trưng đầu vào,
    chia Train/Test 80/20 và đóng gói bộ tiền xử lý ColumnTransformer (chỉ fit trên tập Train).
    """
    t_start = time.time()

    if logger is None:
        logger, log_file = setup_logger(log_dir=LOGS_DIR, prefix="run_02_fe", extra_handler=extra_handler)
    else:
        log_file = getattr(logger, "log_file", "")

    logger.info("=" * 80)
    logger.info("BẮT ĐẦU CHẶNG 02: LÀM SẠCH DỮ LIỆU & TẠO 7 ĐẶC TRƯNG CHUẨN EDA")
    logger.info("=" * 80)
    log_environment(logger, seed=RANDOM_SEED)

    raw_path = Path(raw_csv_path) if raw_csv_path else RAW_CSV
    clean_out = Path(clean_csv_path) if clean_csv_path else CLEAN_CSV
    require_files(
        logger,
        [raw_path],
        hint=f"Tệp '{raw_path.name}' chưa có trong '{raw_path.parent}'."
    )

    # 1. Làm sạch, cắt bỏ 15 cột thừa và khử trùng lặp
    logger.info("--- [BƯỚC 1/5]: LÀM SẠCH DỮ LIỆU THÔ, CẮT 15 CỘT THỪA & KHỬ TRÙNG LẶP ---")
    with timed(logger, f"Nạp dữ liệu thô từ {raw_path.name}"):
        df_raw = pd.read_csv(raw_path, low_memory=False)
    logger.info(f"  • Dữ liệu thô ban đầu: {len(df_raw):,} dòng ({df_raw.shape[1]} cột).")

    with timed(logger, "Lọc đơn hủy, đơn lỗi/0 đồng, giữ 9 cột sạch, khử trùng lặp và điền khuyết"):
        df_clean, cleaning_stats = clean_raw_sales_data(df_raw)
        clean_out.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(clean_out, index=False)
    logger.info(f"  • Loại đơn hủy (Cancelled): {cleaning_stats['cancelled_removed']:,} dòng.")
    logger.info(f"  • Loại đơn thiếu/<=0 Amount hoặc Qty: {cleaning_stats['invalid_amount_qty_removed']:,} dòng.")
    logger.info(f"  • Loại dòng trùng lặp: {cleaning_stats['duplicates_removed']:,} dòng.")
    logger.info(f"  ✓ Dữ liệu sạch còn lại: {cleaning_stats['clean_rows']:,} dòng ({df_clean.shape[1]} cột).")

    # 2. Tạo 7 đặc trưng nghiệp vụ khớp 100% bằng chứng EDA
    logger.info("--- [BƯỚC 2/5]: TẠO 7 ĐẶC TRƯNG NGHIỆP VỤ ---")
    with timed(logger, "Tạo log_qty, month (bỏ thứ trong tuần), is_promoted, is_b2b và state_grouped"):
        df_feat = extract_domain_features(df_clean)
    logger.info("  • Đã trích xuất 7 đặc trưng đầu vào: log_qty, month, is_promoted, is_b2b, Category, Size, state_grouped.")

    # 3. Kiểm tra đa cộng tuyến & chia Train/Test 80/20
    logger.info("--- [BƯỚC 3/5]: KIỂM TRA ĐA CỘNG TUYẾN & CHIA TRAIN/TEST 80/20 ---")
    with timed(logger, "Quét các cặp đặc trưng số tương quan cao (|r| > 0.6)"):
        collinear_pairs = detect_collinear_features(df_feat, threshold=0.6)
    if collinear_pairs:
        logger.info(f"  • Phát hiện {len(collinear_pairs)} cặp tương quan cao: {collinear_pairs}.")
    else:
        logger.info("  ✓ Không có cặp đặc trưng số nào vượt ngưỡng |r| > 0.6 (toàn bộ 4 biến số độc lập).")

    with timed(logger, "Chia Train/Test 80/20 và lấy log1p cho biến mục tiêu Amount"):
        X_train, X_test, y_train, y_test, y_train_raw, y_test_raw = split_train_test(
            df_feat, test_size=0.2, random_state=RANDOM_SEED
        )
    overlap_count = len(set(X_train.index).intersection(set(X_test.index)))
    logger.info(f"  • Train: {len(X_train):,} mẫu (80%) | Test: {len(X_test):,} mẫu (20%) | Số đặc trưng: {X_train.shape[1]}.")
    logger.info(f"  • Doanh số TB: Train={np.mean(y_train_raw):.2f} INR | Test={np.mean(y_test_raw):.2f} INR | Trùng lặp Train/Test={overlap_count}.")

    # 4. Fit bộ tiền xử lý duy nhất trên tập Train
    logger.info("--- [BƯỚC 4/5]: CHUẨN HÓA SỐ & MÃ HÓA PHÂN LOẠI (FIT TRÊN TRAIN) ---")
    with timed(logger, "Khớp ColumnTransformer (StandardScaler + OneHotEncoder) trên tập Train"):
        num_cols = list(NUMERIC_COLS)
        cat_cols = list(CATEGORICAL_COLS)
        preprocessor = build_column_transformer(num_cols, cat_cols)
        preprocessor.fit(X_train)
        total_dim = preprocessor.transform(X_train).shape[1]
    logger.info(f"  • Ma trận đầu vào cho mô hình: {total_dim} cột ({len(num_cols)} số + {total_dim - len(num_cols)} cột nhị phân One-Hot).")

    # 5. Lưu hiện vật bàn giao
    logger.info("--- [BƯỚC 5/5]: LƯU DỮ LIỆU ĐÃ XỬ LÝ & BỘ TIỀN XỬ LÝ ---")
    with timed(logger, "Xuất train.csv, test.csv, train_test_data.joblib và preprocessor.joblib"):
        export_train_test_csv(X_train, X_test, y_train_raw, y_test_raw, PROCESSED_DIR)
        splits_data = {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "y_train_raw": y_train_raw,
            "y_test_raw": y_test_raw,
            "num_cols": num_cols,
            "cat_cols": cat_cols
        }
        joblib.dump(splits_data, TRAIN_TEST_JOBLIB)
        joblib.dump(preprocessor, PREPROCESSOR_JOBLIB)

    total_duration = round(time.time() - t_start, 2)

    feature_descriptions = [
        {"feature": "log_qty", "type": "Biến số", "description": "Log của số lượng đặt mua log(1 + Qty), đồng bộ thang đo tuyến tính với log(Amount)"},
        {"feature": "month", "type": "Biến số", "description": "Tháng đặt hàng (3, 4, 5, 6) tách từ cột Date (không tách thứ vì 7 thứ phẳng lì)"},
        {"feature": "is_promoted", "type": "Nhị phân (0/1)", "description": "1 nếu đơn có mã khuyến mãi (promotion-ids), 0 nếu không"},
        {"feature": "is_b2b", "type": "Nhị phân (0/1)", "description": "1 nếu là đơn doanh nghiệp mua sỉ (B2B), 0 nếu khách lẻ"},
        {"feature": "Category", "type": "Phân loại", "description": "Ngành hàng thời trang (9 nhóm: Set, kurta, Western Dress, Top...)"},
        {"feature": "Size", "type": "Phân loại", "description": "Kích cỡ sản phẩm (11 nhóm: XS, S, M, L, XL, 4XL–6XL, Free...)"},
        {"feature": "state_grouped", "type": "Phân loại", "description": "Top 10 bang có doanh thu cao nhất (chuẩn hóa chữ hoa) hoặc nhóm 'Other'"}
    ]

    stage_data = {
        "stage": "02",
        "status": "success",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "duration_sec": total_duration,
        "log_file": Path(str(log_file)).name if log_file else "",
        "metrics": {
            "raw_rows": cleaning_stats["raw_rows"],
            "cancelled_removed": cleaning_stats["cancelled_removed"],
            "invalid_amount_qty_removed": cleaning_stats["invalid_amount_qty_removed"],
            "duplicates_removed": cleaning_stats["duplicates_removed"],
            "clean_rows": cleaning_stats["clean_rows"],
            "train_size": len(X_train),
            "test_size": len(X_test),
            "train_amount_mean": round(float(np.mean(y_train_raw)), 2),
            "test_amount_mean": round(float(np.mean(y_test_raw)), 2),
            "train_amount_std": round(float(np.std(y_train_raw)), 2),
            "test_amount_std": round(float(np.std(y_test_raw)), 2),
            "data_leakage_overlap": overlap_count,
            "total_features_dim": total_dim,
            "num_features_dim": len(num_cols),
            "cat_encoded_dim": total_dim - len(num_cols)
        },
        "tables": {
            "domain_features_summary": feature_descriptions,
            "collinear_features": [f"{p[0]} - {p[1]} (|r|={p[2]:.2f})" for p in collinear_pairs]
        }
    }
    save_stage_result("02", stage_data)
    build_report_02()
    build_index()

    logger.info(f"HOÀN THÀNH CHẶNG 02 TRONG {total_duration:.2f}s.")
    return stage_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chặng 02: Làm sạch dữ liệu & Tạo 7 đặc trưng chuẩn EDA")
    parser.add_argument("--raw-csv", type=str, default=str(RAW_CSV), help="Đường dẫn tệp Amazon Sale Report.csv")
    parser.add_argument("--clean-csv", type=str, default=str(CLEAN_CSV), help="Đường dẫn lưu tệp dữ liệu sạch")
    args = parser.parse_args()
    main(raw_csv_path=args.raw_csv, clean_csv_path=args.clean_csv)
