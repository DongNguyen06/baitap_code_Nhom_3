import logging
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

# Cấu hình UTF-8 cho console Windows
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import LOGS_DIR


class TimedBlock:
    """Đối tượng lưu trữ thời gian thực thi của một khối xử lý."""
    def __init__(self, step_name: str):
        self.step_name = step_name
        self.elapsed: float = 0.0


def setup_logger(
    log_dir: Path = None,
    name: str = None,
    prefix: str = "run",
    extra_handler: logging.Handler = None
) -> tuple:
    """
    Cấu hình bộ ghi nhật ký (Logger) chuẩn:
    - Ghi đồng thời ra console và tệp logs/{prefix}_{YYYYMMDD_HHMMSS}.log (UTF-8).
    - Hỗ trợ extra_handler để chia sẻ luồng log với pipeline tổng hợp.
    """
    if log_dir is None:
        log_dir = LOGS_DIR
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{prefix}_{timestamp}.log"

    if name is None:
        name = f"{prefix}_{timestamp}"

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Xóa handlers cũ nếu có
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%H:%M:%S"
    )

    # 1. File Handler (UTF-8)
    file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 2. Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 3. Extra Handler (nếu được truyền từ run_pipeline)
    if extra_handler is not None:
        logger.addHandler(extra_handler)

    logger.propagate = False
    logger.log_file = log_file
    logger.file_handler = file_handler

    return logger, log_file


@contextmanager
def timed(logger: logging.Logger, step: str):
    """Context manager ghi nhận thời gian thực thi bước xử lý."""
    block = TimedBlock(step)
    logger.info(f"▶ BẮT ĐẦU: {step}")
    t0 = time.time()
    try:
        yield block
        block.elapsed = round(time.time() - t0, 2)
        logger.info(f"✔ XONG: {step} ({block.elapsed:.2f}s)")
    except Exception as e:
        block.elapsed = round(time.time() - t0, 2)
        logger.error(f"✖ LỖI tại bước [{step}] sau {block.elapsed:.2f}s: {e}")
        raise
