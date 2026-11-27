import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# -----------------------------------------------------------------------------
# 1. ĐỊNH NGHĨA ĐƯỜNG DẪN TẬP TRUNG (CENTRALIZED PATHS)
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DATA_SCRIPTS_DIR = DATA_DIR / "scripts"

DOCS_DIR = BASE_DIR / "docs"
REPORT_DIR = DOCS_DIR / "report"
IMAGES_DIR = DOCS_DIR / "images"

MODELS_DIR = BASE_DIR / "models"
ALGORITHMS_DIR = MODELS_DIR / "algorithms"
SAVED_MODELS_DIR = MODELS_DIR / "saved_models"

LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"

for folder in [RAW_DIR, PROCESSED_DIR, DATA_SCRIPTS_DIR, REPORT_DIR, IMAGES_DIR, ALGORITHMS_DIR, SAVED_MODELS_DIR, LOGS_DIR, OUTPUTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# 2. CÁC TỆP DỮ LIỆU & HIỆN VẬT CỐT LÕI
# -----------------------------------------------------------------------------
RAW_DATA_PATH = RAW_DIR / "boston_housing.csv"
RAW_CSV = RAW_DATA_PATH
CLEAN_CSV = PROCESSED_DIR / "clean_boston_housing.csv"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
TRAIN_TEST_JOBLIB = PROCESSED_DIR / "train_test_data.joblib"
PREPROCESSOR_JOBLIB = SAVED_MODELS_DIR / "preprocessor.joblib"
MLP_MODEL_PATH = SAVED_MODELS_DIR / "mlp_house_price.pt"
METADATA_JSON = SAVED_MODELS_DIR / "metadata.json"

RANDOM_SEED = 42
RANDOM_STATE = 42
TEST_SIZE = 0.2

# 13 đặc trưng & biến mục tiêu trong tệp gốc boston_housing.csv (Read-Only ở Chặng 1)
RAW_FEATURE_NAMES = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM",
    "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"
]
RAW_TARGET_NAME = "MEDV"
DROPPED_RAW_FEATURES = ["RAD"]

# Ánh xạ tên cột gốc -> tên tiếng Anh dễ đọc áp dụng từ Chặng 2 trở đi
COLUMN_RENAME_MAP = {
    "CRIM": "crime_rate",
    "ZN": "large_lot_zone_pct",
    "INDUS": "industrial_area_pct",
    "CHAS": "charles_river_border",
    "NOX": "air_pollution_nox",
    "RM": "avg_rooms",
    "AGE": "old_houses_pct",
    "DIS": "distance_to_jobs",
    "TAX": "property_tax_rate",
    "PTRATIO": "pupil_teacher_ratio",
    "B": "black_pop_index",
    "LSTAT": "low_income_pct",
    "MEDV": "house_price_k_usd",
}

# Chú thích tiếng Việt cho 14 cột gốc (dùng ở Chặng 1 & bảng quy đổi Chặng 2)
RAW_COLUMN_VI_MAP = {
    "CRIM": "Tỷ lệ tội phạm bình quân đầu người",
    "ZN": "% đất quy hoạch lô lớn (> 25,000 sq.ft)",
    "INDUS": "% diện tích đất công nghiệp / phi bán lẻ",
    "CHAS": "Giáp sông Charles (1 = có, 0 = không)",
    "NOX": "Nồng độ khí thải ô nhiễm NOx (phần 10 triệu)",
    "RM": "Số phòng trung bình mỗi căn nhà",
    "AGE": "% nhà cũ xây trước năm 1940",
    "DIS": "Khoảng cách tới 5 trung tâm việc làm ở Boston",
    "RAD": "Chỉ số gần đường cao tốc hướng tâm",
    "TAX": "Mức thuế bất động sản (trên $10,000)",
    "PTRATIO": "Tỷ lệ học sinh / giáo viên",
    "B": "Chỉ số tỷ lệ cư dân gốc Phi (công thức gốc 1978)",
    "LSTAT": "% dân cư thu nhập thấp",
    "MEDV": "Giá nhà trung vị (đơn vị $1,000 USD)",
}

# 12 đặc trưng & biến mục tiêu sau khi loại RAD và đổi tên sang tiếng Anh rõ nghĩa
FEATURE_NAMES = [COLUMN_RENAME_MAP[col] for col in RAW_FEATURE_NAMES if col not in DROPPED_RAW_FEATURES]
TARGET_NAME = COLUMN_RENAME_MAP[RAW_TARGET_NAME]

# Chú thích tiếng Việt theo tên cột mới (dùng ở Chặng 2, 3, 4 & Demo)
FEATURE_VI_MAP = {new_col: RAW_COLUMN_VI_MAP[raw_col] for raw_col, new_col in COLUMN_RENAME_MAP.items()}


# -----------------------------------------------------------------------------
# 3. QUẢN LÝ DỮ LIỆU PHONG BÌ (ENVELOPE PATTERN)
# -----------------------------------------------------------------------------
def _json_serializable(obj):
    """Bộ chuyển đổi an toàn cho các kiểu dữ liệu NumPy / Pandas sang JSON."""
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    return str(obj)


def save_stage_result(stage_id: str, data: dict) -> Path:
    """
    Lưu phong bì dữ liệu chặng vào outputs/stage_{stage_id}.json
    Định dạng chuẩn phong bì đồng bộ Practice 1, 2, 3.
    """
    now_iso = datetime.now().isoformat()
    envelope = {
        "stage": stage_id,
        "status": data.get("status", "success"),
        "started_at": data.get("started_at", now_iso),
        "finished_at": data.get("finished_at", now_iso),
        "updated_at": data.get("updated_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        "duration_sec": round(float(data.get("duration_sec", 0.0)), 2),
        "quick_mode": bool(data.get("quick_mode", False)),
        "log_file": str(data.get("log_file", "")),
        "config": data.get("config", {}),
        "metrics": data.get("metrics", {}),
        "tables": data.get("tables", {}),
        "figures": data.get("figures", []),
        "timings": data.get("timings", {})
    }
    for k, v in data.items():
        if k not in envelope:
            envelope[k] = v

    target_file = OUTPUTS_DIR / f"stage_{stage_id}.json"
    with open(target_file, "w", encoding="utf-8") as f:
        json.dump(envelope, f, ensure_ascii=False, indent=2, default=_json_serializable)
    return target_file


def load_stage_result(stage_id: str) -> dict:
    """Nạp dữ liệu phong bì kết quả chặng từ outputs/stage_{stage_id}.json."""
    target_file = OUTPUTS_DIR / f"stage_{stage_id}.json"
    if not target_file.exists():
        return None
    try:
        with open(target_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def require_files(logger, paths: list, hint: str = "") -> None:
    """Kiểm tra danh sách các file bắt buộc phải tồn tại."""
    missing = [Path(p) for p in paths if not Path(p).exists()]
    if missing:
        msg = f"Chưa có tệp: {', '.join(p.name for p in missing)}."
        if hint:
            msg += f" Gợi ý: {hint}"
        logger.error(f"✖ ĐIỀU KIỆN TIÊN QUYẾT THẤT BẠI: {msg}")
        sys.exit(1)


def save_figure(fig, filename: str, dpi: int = 200) -> Path:
    """Lưu biểu đồ Matplotlib vào docs/images/{filename}."""
    dest = IMAGES_DIR / filename
    fig.savefig(str(dest), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return dest
