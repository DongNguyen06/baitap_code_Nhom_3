"""
Module: eda.py
Dự án: Practice 4: Predicting House Prices — Group 3
Mục tiêu: Phân tích Khám phá Dữ liệu (Exploratory Data Analysis - EDA)
Nguyên tắc: Read-Only 100% trên dữ liệu thô (boston_housing.csv).
Xuất 4 biểu đồ chuẩn vào docs/images/:
  - eda_01_target_distribution.png
  - eda_02_features_boxplots.png
  - eda_03_top_features_scatter.png
  - eda_04_correlation_heatmap.png
"""

from pathlib import Path
from typing import Dict, Any, Optional, List
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "boston_housing.csv"
IMAGES_DIR = BASE_DIR / "docs" / "images"

FEATURE_NAMES = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM",
    "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"
]
TARGET_NAME = "MEDV"


def compute_eda_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Tính toán thống kê mô tả chuyên sâu trên dữ liệu Boston Housing:
    - Mean, Std, Median, Min, Max, Q25, Q75, IQR, Skewness, Kurtosis, Số ngoại lai IQR.
    - Hệ số tương quan Pearson của 13 đặc trưng với giá nhà MEDV.
    """
    stats_dict: Dict[str, Any] = {}
    for col in df.columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        q25 = float(series.quantile(0.25))
        q75 = float(series.quantile(0.75))
        iqr = q75 - q25
        lower = q25 - 1.5 * iqr
        upper = q75 + 1.5 * iqr
        outliers = series[(series < lower) | (series > upper)]

        stats_dict[col] = {
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std()), 4),
            "median": round(float(series.median()), 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "q25": round(q25, 4),
            "q75": round(q75, 4),
            "iqr": round(iqr, 4),
            "skewness": round(float(series.skew()), 3),
            "kurtosis": round(float(series.kurtosis()), 3),
            "outliers_count": int(len(outliers))
        }

    df_num = df.apply(pd.to_numeric, errors="coerce")
    corr_matrix = df_num.corr()
    medv_corr = corr_matrix[TARGET_NAME].sort_values(ascending=False).to_dict()
    medv_corr_clean = {k: round(float(v), 4) for k, v in medv_corr.items()}

    return {
        "n_samples": int(len(df)),
        "n_columns": int(len(df.columns)),
        "n_features": int(len(FEATURE_NAMES)),
        "missing_total": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_stats": stats_dict.get(TARGET_NAME, {}),
        "numeric_stats": stats_dict,
        "correlations_with_medv": medv_corr_clean
    }


def generate_eda_figures(df: pd.DataFrame, output_dir: Optional[Path] = None) -> List[Path]:
    """
    Vẽ và lưu 4 biểu đồ EDA tiêu chuẩn vào docs/images/:
    1. eda_01_target_distribution.png
    2. eda_02_features_boxplots.png
    3. eda_03_top_features_scatter.png
    4. eda_04_correlation_heatmap.png
    """
    out_dir = Path(output_dir) if output_dir else IMAGES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    df_num = df.apply(pd.to_numeric, errors="coerce")
    saved_paths: List[Path] = []

    # 1. eda_01_target_distribution.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    medv = df_num[TARGET_NAME]
    ax1.hist(medv, bins=30, color="#2563eb", edgecolor="black", alpha=0.82)
    ax1.axvline(medv.mean(), color="#dc2626", linestyle="--", linewidth=1.8, label=f"Mean: {medv.mean():.2f}")
    ax1.axvline(medv.median(), color="#d97706", linestyle="-.", linewidth=1.8, label=f"Median: {medv.median():.2f}")
    ax1.set_title("Phân phối Giá nhà Trung vị (MEDV - $1,000s)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Giá nhà MEDV ($1,000s)")
    ax1.set_ylabel("Tần số (Số lượng căn nhà)")
    ax1.legend()
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    ax2.boxplot(medv, vert=True, patch_artist=True, boxprops=dict(facecolor="#93c5fd", color="#1e40af"),
                medianprops=dict(color="#dc2626", linewidth=2))
    ax2.set_title("Biểu đồ Hộp (Boxplot) & Ngoại lai MEDV", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Giá nhà MEDV ($1,000s)")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    plt.suptitle("EDA 01: Khảo sát Phân phối & Ngoại lai Biến Mục tiêu (MEDV)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    p1 = out_dir / "eda_01_target_distribution.png"
    plt.savefig(p1, dpi=200)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. eda_02_features_boxplots.png
    fig, ax = plt.subplots(figsize=(13, 5.5))
    X_df = df_num[FEATURE_NAMES]
    X_z = (X_df - X_df.mean()) / X_df.std()
    bp = ax.boxplot([X_z[col].values for col in FEATURE_NAMES], labels=FEATURE_NAMES, patch_artist=True)
    for box in bp["boxes"]:
        box.set(facecolor="#bfdbfe", edgecolor="#1d4ed8")
    for median in bp["medians"]:
        median.set(color="#dc2626", linewidth=1.8)
    ax.axhline(0, color="#64748b", linestyle="--", linewidth=1)
    ax.set_title("EDA 02: Phân bố & Ngoại lai IQR của 13 Đặc trưng (Sau Chuẩn hóa Z-score)", fontsize=13, fontweight="bold")
    ax.set_xlabel("13 Đặc trưng Bất động sản Boston")
    ax.set_ylabel("Giá trị Z-score ((x - μ) / σ)")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    p2 = out_dir / "eda_02_features_boxplots.png"
    plt.savefig(p2, dpi=200)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. eda_03_top_features_scatter.png
    top_feats = [
        ("RM", "Số phòng trung bình (RM)", "#2563eb"),
        ("LSTAT", "Tỷ lệ dân cư thu nhập thấp (LSTAT %)", "#dc2626"),
        ("PTRATIO", "Tỷ lệ Học sinh / Giáo viên (PTRATIO)", "#059669"),
        ("INDUS", "Tỷ lệ đất công nghiệp phi bán lẻ (INDUS)", "#d97706")
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.ravel()
    for idx, (col, label, color) in enumerate(top_feats):
        ax = axes[idx]
        x_val = df_num[col].values
        y_val = medv.values
        r_val = np.corrcoef(x_val, y_val)[0, 1]
        ax.scatter(x_val, y_val, alpha=0.6, color=color, edgecolors="k", s=32, label="Mẫu thực tế")
        m, b = np.polyfit(x_val, y_val, 1)
        xs = np.linspace(x_val.min(), x_val.max(), 100)
        ax.plot(xs, m * xs + b, color="black", linestyle="--", linewidth=1.8, label=f"Xu hướng tuyến tính (r = {r_val:+.2f})")
        ax.set_title(f"{col} vs MEDV (Pearson r = {r_val:+.4f})", fontsize=11, fontweight="bold")
        ax.set_xlabel(label)
        ax.set_ylabel("Giá nhà MEDV ($1,000s)")
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.6)
    plt.suptitle("EDA 03: Quan hệ Đa biến giữa Top 4 Đặc trưng Trọng yếu và Giá nhà MEDV", fontsize=13, fontweight="bold")
    plt.tight_layout()
    p3 = out_dir / "eda_03_top_features_scatter.png"
    plt.savefig(p3, dpi=200)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. eda_04_correlation_heatmap.png
    corr_matrix = df_num.corr()
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    cax = ax.matshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(cax, fraction=0.046, pad=0.04)
    cols = list(df_num.columns)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="left", fontsize=9)
    ax.set_yticklabels(cols, fontsize=9)
    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr_matrix.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color="white" if abs(val) > 0.5 else "black", fontsize=8)
    plt.title("EDA 04: Ma Trận Tương Quan Pearson (13 Đặc Trưng & MEDV)", fontsize=13, fontweight="bold", pad=25)
    plt.tight_layout()
    p4 = out_dir / "eda_04_correlation_heatmap.png"
    plt.savefig(p4, dpi=200)
    plt.close(fig)
    saved_paths.append(p4)

    # Đồng thời lưu bản sao vào tên cũ để tương thích ngược nếu có script gọi
    import shutil
    shutil.copyfile(p1, out_dir / "target_distribution.png")
    shutil.copyfile(p4, out_dir / "correlation_heatmap.png")

    return saved_paths


def run_eda(data_path: Optional[Path] = None, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Hàm điều phối chạy EDA toàn diện: tính thống kê và xuất 4 biểu đồ."""
    path = Path(data_path) if data_path else RAW_DATA_PATH
    df = pd.read_csv(path)
    summary = compute_eda_summary(df)
    figures = generate_eda_figures(df, output_dir)
    summary["figures"] = [str(p.name) for p in figures]
    return summary


if __name__ == "__main__":
    res = run_eda()
    print(f"Hoàn tất EDA: {res['n_samples']} mẫu | Đã xuất {len(res['figures'])} biểu đồ: {res['figures']}")
