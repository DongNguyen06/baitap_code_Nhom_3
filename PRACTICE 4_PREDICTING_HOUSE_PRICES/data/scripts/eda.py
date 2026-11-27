"""
Module: eda.py
Dự án: Practice 4: Predicting House Prices — Nhóm 3
Mục tiêu: Phân tích Khám phá Dữ liệu (Exploratory Data Analysis - EDA)
Nguyên tắc: Chỉ đọc 100% trên dữ liệu thô (boston_housing.csv), không nhắc tên mô hình/thuật toán.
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
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import (
    RAW_DATA_PATH,
    IMAGES_DIR,
    RAW_FEATURE_NAMES,
    RAW_TARGET_NAME,
    RAW_COLUMN_VI_MAP,
)


def compute_eda_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Tính toán thống kê mô tả trên dữ liệu thô Boston Housing:
    - Mean, Std, Median, Min, Max, Q25, Q75, IQR, Kurtosis, Số & Tỷ lệ ngoại lai IQR.
    - Hệ số tương quan Pearson của 13 đặc trưng với giá nhà MEDV và các cặp đa cộng tuyến |r| >= 0.7.
    """
    stats_dict: Dict[str, Any] = {}
    n_total = max(1, len(df))

    for col in df.columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        q25 = float(series.quantile(0.25))
        q75 = float(series.quantile(0.75))
        iqr = q75 - q25
        lower = q25 - 1.5 * iqr
        upper = q75 + 1.5 * iqr
        outliers = series[(series < lower) | (series > upper)]

        stats_dict[col] = {
            "vi_meaning": RAW_COLUMN_VI_MAP.get(col, ""),
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std()), 4),
            "median": round(float(series.median()), 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "q25": round(q25, 4),
            "q75": round(q75, 4),
            "iqr": round(iqr, 4),
            "iqr_lower": round(lower, 4),
            "iqr_upper": round(upper, 4),
            "kurtosis": round(float(series.kurtosis()), 3),
            "outliers_count": int(len(outliers)),
            "outliers_ratio": round(float(len(outliers) / n_total * 100.0), 2),
        }

    df_num = df.apply(pd.to_numeric, errors="coerce")
    corr_matrix = df_num.corr()
    medv_corr = corr_matrix[RAW_TARGET_NAME].sort_values(ascending=False).to_dict()
    medv_corr_clean = {k: round(float(v), 4) for k, v in medv_corr.items()}

    # Liệt kê các cặp đặc trưng có đa cộng tuyến mạnh |r| >= 0.7
    feat_corr = df_num[RAW_FEATURE_NAMES].corr()
    high_corr_pairs = []
    for i in range(len(RAW_FEATURE_NAMES)):
        for j in range(i + 1, len(RAW_FEATURE_NAMES)):
            c_a, c_b = RAW_FEATURE_NAMES[i], RAW_FEATURE_NAMES[j]
            r_ab = float(feat_corr.iloc[i, j])
            if abs(r_ab) >= 0.7:
                high_corr_pairs.append({
                    "col_a": c_a,
                    "col_b": c_b,
                    "vi_a": RAW_COLUMN_VI_MAP.get(c_a, ""),
                    "vi_b": RAW_COLUMN_VI_MAP.get(c_b, ""),
                    "corr": round(r_ab, 4),
                })
    high_corr_pairs.sort(key=lambda item: abs(item["corr"]), reverse=True)

    # Đối chiếu tương quan của RAD và TAX trên tập chưa lọc và sau khi loại mẫu chặn trần MEDV = 50.0 (chỉ đọc)
    capped_count = int((df_num[RAW_TARGET_NAME] >= 50.0).sum())
    df_nocap = df_num[df_num[RAW_TARGET_NAME] < 50.0]

    return {
        "n_samples": int(len(df)),
        "n_columns": int(len(df.columns)),
        "n_features": int(len(RAW_FEATURE_NAMES)),
        "missing_total": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "capped_medv_50_count": capped_count,
        "capped_medv_50_ratio": round(float(capped_count / n_total * 100.0), 2),
        "rad_tax_corr": round(float(feat_corr.loc["RAD", "TAX"]), 4),
        "rad_medv_corr": medv_corr_clean.get("RAD", 0.0),
        "tax_medv_corr": medv_corr_clean.get("TAX", 0.0),
        "rad_medv_corr_nocap": round(float(df_nocap["RAD"].corr(df_nocap[RAW_TARGET_NAME])), 4),
        "tax_medv_corr_nocap": round(float(df_nocap["TAX"].corr(df_nocap[RAW_TARGET_NAME])), 4),
        "target_stats": stats_dict.get(RAW_TARGET_NAME, {}),
        "numeric_stats": stats_dict,
        "correlations_with_medv": medv_corr_clean,
        "high_corr_pairs": high_corr_pairs,
    }


def generate_eda_figures(df: pd.DataFrame, output_dir: Optional[Path] = None) -> List[Path]:
    """
    Vẽ và lưu đúng 4 biểu đồ EDA tiêu chuẩn vào docs/images/ (không nhân bản file trùng):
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
    medv = df_num[RAW_TARGET_NAME]
    capped_n = int((medv >= 50.0).sum())
    ax1.hist(medv, bins=30, color="#2563eb", edgecolor="black", alpha=0.82)
    ax1.axvline(medv.mean(), color="#dc2626", linestyle="--", linewidth=1.8, label=f"Trung bình (Mean): {medv.mean():.2f}")
    ax1.axvline(medv.median(), color="#d97706", linestyle="-.", linewidth=1.8, label=f"Trung vị (Median): {medv.median():.2f}")
    ax1.axvline(50.0, color="#7c3aed", linestyle=":", linewidth=2.0, label=f"Mức giới hạn trần 50.0 ({capped_n} khu)")
    ax1.set_title("Phân Phối Giá Nhà Trung Vị (MEDV — $1,000 USD)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Giá nhà MEDV ($1,000 USD)")
    ax1.set_ylabel("Số khu vực (tần suất)")
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    ax2.boxplot(
        medv,
        vert=True,
        patch_artist=True,
        boxprops=dict(facecolor="#93c5fd", color="#1e40af"),
        medianprops=dict(color="#dc2626", linewidth=2),
    )
    ax2.set_title("Biểu Đồ Hộp (Boxplot) Giá Nhà MEDV", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Giá nhà MEDV ($1,000 USD)")
    ax2.set_xticks([])
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    plt.suptitle("EDA 01: Phân Phối Giá Nhà MEDV & Cụm 16 Khu Ghi Giới Hạn Mức Trần $50k", fontsize=13, fontweight="bold")
    plt.tight_layout()
    p1 = out_dir / "eda_01_target_distribution.png"
    plt.savefig(p1, dpi=200)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. eda_02_features_boxplots.png — Lưới 3x5 riêng từng đặc trưng theo đúng thang đo gốc
    short_vi = {
        "CRIM": "Tỷ lệ tội phạm",
        "ZN": "% đất lô lớn",
        "INDUS": "% đất công nghiệp",
        "CHAS": "Giáp sông Charles (0/1)",
        "NOX": "Ô nhiễm khí NOx",
        "RM": "Số phòng trung bình",
        "AGE": "% nhà cũ (<1940)",
        "DIS": "KC tới nơi làm việc",
        "RAD": "Chỉ số gần cao tốc",
        "TAX": "Thuế nhà đất ($/10k)",
        "PTRATIO": "Tỷ lệ HS / giáo viên",
        "B": "Chỉ số nhân khẩu (B)",
        "LSTAT": "% hộ thu nhập thấp",
    }
    fig, axes = plt.subplots(3, 5, figsize=(16, 9.6))
    axes_flat = axes.ravel()
    for idx, col in enumerate(RAW_FEATURE_NAMES):
        ax = axes_flat[idx]
        vals = df_num[col].values
        title_txt = f"{col}\n({short_vi.get(col, '')})"
        if col == "CHAS":
            cnt_0 = int((vals == 0).sum())
            cnt_1 = int((vals == 1).sum())
            bars = ax.bar(["0 (Không)", "1 (Có)"], [cnt_0, cnt_1], color=["#93c5fd", "#2563eb"], edgecolor="#1e3a8a", width=0.55)
            ax.set_ylim(0, max(cnt_0, cnt_1) * 1.18)
            for b_bar, v in zip(bars, [cnt_0, cnt_1]):
                ax.text(b_bar.get_x() + b_bar.get_width() / 2.0, v + 12, f"{v} khu", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            ax.set_ylabel("Số khu vực", fontsize=8.5)
        else:
            bp = ax.boxplot(
                vals,
                vert=True,
                patch_artist=True,
                boxprops=dict(facecolor="#bfdbfe", edgecolor="#1d4ed8"),
                medianprops=dict(color="#dc2626", linewidth=1.8),
                flierprops=dict(marker="o", markersize=3.5, alpha=0.65),
            )
            ax.set_xticks([])
        ax.set_title(title_txt, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.tick_params(axis="y", labelsize=8.5)

    for extra_idx in range(len(RAW_FEATURE_NAMES), len(axes_flat)):
        axes_flat[extra_idx].axis("off")

    plt.suptitle("EDA 02: Phân Bố Riêng Từng Đặc Trưng Theo Đúng Thang Đo Gốc (13 Đặc Trưng)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = out_dir / "eda_02_features_boxplots.png"
    plt.savefig(p2, dpi=200)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. eda_03_top_features_scatter.png — Lọc các đặc trưng tương quan mạnh đạt mốc |r| >= 0.65 với MEDV (xếp theo |r| giảm dần)
    corr_medv = df_num[RAW_FEATURE_NAMES].corrwith(medv)
    strong_mask = corr_medv.abs() >= 0.65
    selected_cols = corr_medv[strong_mask].abs().sort_values(ascending=False).index.tolist()
    scatter_meta = {
        "LSTAT": ("LSTAT — % dân cư thu nhập thấp", "#dc2626"),
        "RM": ("RM — Số phòng trung bình mỗi nhà", "#2563eb"),
    }
    n_cols = min(2, max(1, len(selected_cols)))
    n_rows = max(1, int(np.ceil(len(selected_cols) / n_cols)))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.5, 5.2 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, col in enumerate(selected_cols):
        ax = axes_flat[idx]
        label, color = scatter_meta.get(col, (f"{col} — {short_vi.get(col, '')}", "#2563eb"))
        x_val = df_num[col].values
        y_val = medv.values
        r_val = float(np.corrcoef(x_val, y_val)[0, 1])
        ax.scatter(x_val, y_val, alpha=0.6, color=color, edgecolors="k", s=34, label="Khu vực thực tế")
        m, b = np.polyfit(x_val, y_val, 1)
        xs = np.linspace(x_val.min(), x_val.max(), 100)
        ax.plot(xs, m * xs + b, color="black", linestyle="--", linewidth=1.8, label=f"Đường xu hướng (r = {r_val:+.4f})")
        ax.set_title(f"{label} (r = {r_val:+.4f})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(label, fontsize=9.5)
        ax.set_ylabel("Giá nhà MEDV ($1,000 USD)", fontsize=9.5)
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.6)
    for extra_idx in range(len(selected_cols), len(axes_flat)):
        axes_flat[extra_idx].axis("off")
    plt.suptitle(
        f"EDA 03: Quan Hệ Giữa {len(selected_cols)} Đặc Trưng Tương Quan Mạnh (|r| >= 0.65) Và Giá Nhà MEDV",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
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
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color="white" if abs(val) > 0.5 else "black",
                fontsize=8,
            )
    plt.title("EDA 04: Ma Trận Tương Quan Pearson (13 Đặc Trưng Gốc & Giá Nhà MEDV)", fontsize=13, fontweight="bold", pad=25)
    plt.tight_layout()
    p4 = out_dir / "eda_04_correlation_heatmap.png"
    plt.savefig(p4, dpi=200)
    plt.close(fig)
    saved_paths.append(p4)

    return saved_paths


def run_eda(data_path: Optional[Path] = None, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Hàm điều phối chạy EDA: tính thống kê và xuất 4 biểu đồ."""
    path = Path(data_path) if data_path else RAW_DATA_PATH
    df = pd.read_csv(path)
    summary = compute_eda_summary(df)
    figures = generate_eda_figures(df, output_dir)
    summary["figures"] = [str(p.name) for p in figures]
    return summary


if __name__ == "__main__":
    res = run_eda()
    print(f"Hoàn tất EDA: {res['n_samples']} mẫu | Đã xuất {len(res['figures'])} biểu đồ: {res['figures']}")
