"""
Module cấu hình đường dẫn tập trung và lưu/đọc kết quả gọn cho các chặng trong Practice 2.
"""
import json
from datetime import datetime
from pathlib import Path
import sys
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

# 1. Đường dẫn thư mục cốt lõi
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DOCS_DIR = BASE_DIR / "docs"
REPORT_DIR = DOCS_DIR / "report"
IMAGES_DIR = DOCS_DIR / "images"
MODELS_DIR = BASE_DIR / "models"
SAVED_MODELS_DIR = MODELS_DIR / "saved_models"
LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"

for directory in [PROCESSED_DIR, REPORT_DIR, IMAGES_DIR, SAVED_MODELS_DIR, LOGS_DIR, OUTPUTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# 2. Các tệp dữ liệu và hiện vật chuẩn
RAW_CSV = RAW_DIR / "Amazon Sale Report.csv"
CLEAN_CSV = PROCESSED_DIR / "clean_amazon_sales.csv"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
TRAIN_TEST_JOBLIB = PROCESSED_DIR / "train_test_data.joblib"
PREPROCESSOR_JOBLIB = SAVED_MODELS_DIR / "preprocessor.joblib"

RANDOM_SEED = 42


def _json_serializable(obj):
    """Chuyển đổi an toàn kiểu dữ liệu NumPy/Path sang JSON."""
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
    if isinstance(obj, datetime):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    return str(obj)


def save_stage_result(stage_id: str, data: dict) -> Path:
    """
    Lưu kết quả gọn vào outputs/stage_{stage_id}.json:
    chỉ giữ các trường cốt lõi (stage, status, updated_at, duration_sec, log_file, metrics, tables, figures).
    """
    raw_log = data.get("log_file", "")
    log_name = Path(str(raw_log)).name if raw_log else ""

    envelope = {
        "stage": stage_id,
        "status": data.get("status", "success"),
        "updated_at": data.get("updated_at") or data.get("finished_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "duration_sec": round(float(data.get("duration_sec", 0.0)), 2),
        "log_file": log_name,
        "metrics": data.get("metrics", {}),
        "tables": data.get("tables", {})
    }

    figures = data.get("figures") or []
    if figures:
        envelope["figures"] = [Path(str(f)).name for f in figures]

    target_file = OUTPUTS_DIR / f"stage_{stage_id}.json"
    with open(target_file, "w", encoding="utf-8") as f:
        json.dump(envelope, f, ensure_ascii=False, indent=2, default=_json_serializable)

    return target_file


def load_stage_result(stage_id: str) -> dict:
    """Nạp dữ liệu kết quả chặng từ outputs/stage_{stage_id}.json."""
    target_file = OUTPUTS_DIR / f"stage_{stage_id}.json"
    if not target_file.exists():
        return None
    try:
        with open(target_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def require_files(logger, paths: list, hint: str = "") -> None:
    """Kiểm tra tệp đầu vào bắt buộc; báo lỗi rõ ràng nếu thiếu."""
    missing = [Path(p) for p in paths if not Path(p).exists()]
    if missing:
        msg = f"Chưa có tệp: {', '.join(p.name for p in missing)}."
        if hint:
            msg += f" Gợi ý: {hint}"
        logger.error(f"ĐIỀU KIỆN TIÊN QUYẾT THẤT BẠI: {msg}")
        sys.exit(1)


def save_figure(fig, filename: str, dpi: int = 150) -> Path:
    """Lưu biểu đồ vào docs/images/{filename} và giải phóng bộ nhớ."""
    dest = IMAGES_DIR / filename
    fig.savefig(str(dest), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return dest
