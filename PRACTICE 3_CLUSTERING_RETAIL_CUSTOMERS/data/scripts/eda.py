"""
Module: eda.py
Dự án: Practice 3 — Phân cụm khách hàng bán lẻ (Nhóm 3)
Mục tiêu: Khám phá dữ liệu thô (Read-Only 100% trên Mall_Customers.csv),
tính thống kê mô tả động và xuất 5 biểu đồ EDA vào docs/images/.
"""

from pathlib import Path
from typing import Dict, Any, Optional, List, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Chế độ headless không mở popup GUI
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "Mall_Customers.csv"
IMAGES_DIR = BASE_DIR / "docs" / "images"

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def compute_eda_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Tính toán đầy đủ chỉ số thống kê mô tả, kiểm toán cột, tương quan và ngoại lai trên dữ liệu thô."""
    numeric_cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    stats_dict: Dict[str, Any] = {}
    income_outliers_detail: List[Dict[str, Any]] = []

    for col in numeric_cols:
        series = df[col].dropna()
        q25 = float(series.quantile(0.25))
        q75 = float(series.quantile(0.75))
        iqr = q75 - q25
        lower_bound = q25 - 1.5 * iqr
        upper_bound = q75 + 1.5 * iqr
        outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        outliers = df.loc[outlier_mask, col].tolist()

        if col == "Annual Income (k$)":
            for _, row in df.loc[outlier_mask].iterrows():
                income_outliers_detail.append({
                    "CustomerID": int(row["CustomerID"]),
                    "Gender": str(row["Gender"]),
                    "Age": int(row["Age"]),
                    "income_k": float(row["Annual Income (k$)"]),
                    "spending_score": float(row["Spending Score (1-100)"]),
                })

        stats_dict[col] = {
            "mean": round(float(series.mean()), 2),
            "std": round(float(series.std()), 2),
            "median": round(float(series.median()), 2),
            "min": round(float(series.min()), 2),
            "max": round(float(series.max()), 2),
            "q25": round(q25, 2),
            "q75": round(q75, 2),
            "skewness": round(float(series.skew()), 3),
            "kurtosis": round(float(series.kurtosis()), 3),
            "iqr": round(iqr, 2),
            "outliers_count": len(outliers),
            "outliers_values": outliers,
        }

    # Thống kê giới tính
    gender_counts = {str(k): int(v) for k, v in df["Gender"].value_counts().items()}
    gender_ratio = {k: round(v / len(df) * 100, 1) for k, v in gender_counts.items()}
    gender_stats: Dict[str, Dict[str, float]] = {}
    for g, sub in df.groupby("Gender"):
        gender_stats[str(g)] = {
            "count": int(len(sub)),
            "pct": round(len(sub) / len(df) * 100, 1),
            "age_mean": round(float(sub["Age"].mean()), 2),
            "income_mean": round(float(sub["Annual Income (k$)"].mean()), 2),
            "income_median": round(float(sub["Annual Income (k$)"].median()), 2),
            "spending_mean": round(float(sub["Spending Score (1-100)"].mean()), 2),
            "spending_median": round(float(sub["Spending Score (1-100)"].median()), 2),
        }

    # Phân nhóm độ tuổi & so sánh ngưỡng 40 tuổi
    age_bins = [17, 30, 45, 60, 100]
    age_labels = ["18-30 (Trẻ)", "31-45 (Trưởng thành)", "46-60 (Trung niên)", ">60 (Cao niên)"]
    age_grouped = pd.cut(df["Age"], bins=age_bins, labels=age_labels)
    age_dist = {str(k): int(v) for k, v in age_grouped.value_counts().items()}

    under_40 = df[df["Age"] < 40]
    over_40 = df[df["Age"] >= 40]
    age_40_stats = {
        "under_40_count": int(len(under_40)),
        "under_40_mean_spending": round(float(under_40["Spending Score (1-100)"].mean()), 2),
        "over_or_40_count": int(len(over_40)),
        "over_or_40_mean_spending": round(float(over_40["Spending Score (1-100)"].mean()), 2),
    }

    # Ma trận tương quan Pearson giữa các biến thô
    df_corr = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].copy()
    df_corr["Gender_Male"] = (df["Gender"] == "Male").astype(int)
    corr_mat = df_corr.corr(method="pearson")
    correlations = {
        "income_spending": round(float(corr_mat.loc["Annual Income (k$)", "Spending Score (1-100)"]), 4),
        "age_spending": round(float(corr_mat.loc["Age", "Spending Score (1-100)"]), 4),
        "age_income": round(float(corr_mat.loc["Age", "Annual Income (k$)"]), 4),
        "gender_spending": round(float(corr_mat.loc["Gender_Male", "Spending Score (1-100)"]), 4),
        "gender_income": round(float(corr_mat.loc["Gender_Male", "Annual Income (k$)"]), 4),
        "gender_age": round(float(corr_mat.loc["Gender_Male", "Age"]), 4),
    }

    # Kiểm toán từng cột phục vụ bước tiền xử lý (giữ/bỏ rõ ràng, không nhắc mô hình)
    audit_meta = {
        "CustomerID": ("Loại bỏ ở bước đặc trưng", "Mã định danh duy nhất từ 1 đến 200, không phản ánh hành vi mua sắm"),
        "Gender": ("Giữ & mã hóa nhị phân", "Phân loại Nam/Nữ đầy đủ 100%, chuyển sang 0/1 để khảo sát đa chiều"),
        "Age": ("Giữ & chuẩn hóa thang đo", "Độ tuổi khách hàng (18-70), có xu hướng tương quan âm nhẹ với chi tiêu"),
        "Annual Income (k$)": ("Giữ & chuẩn hóa thang đo", "Thu nhập năm (15-137 k$); giữ nguyên 2 giá trị 137 k$ vì là khách thật"),
        "Spending Score (1-100)": ("Giữ & chuẩn hóa thang đo", "Điểm chi tiêu thang 1-100 do trung tâm thương mại chấm, phân bố rộng"),
    }
    column_audit: List[Dict[str, Any]] = []
    for col in df.columns:
        miss = int(df[col].isnull().sum())
        decision, reason = audit_meta.get(col, ("Giữ lại", "Thuộc tính hợp lệ"))
        column_audit.append({
            "column": str(col),
            "dtype": str(df[col].dtype),
            "missing": miss,
            "missing_pct": round(miss / len(df) * 100, 1),
            "nunique": int(df[col].nunique()),
            "decision": decision,
            "reason": reason,
        })

    return {
        "n_samples": int(len(df)),
        "n_columns": int(len(df.columns)),
        "total_missing": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": list(df.columns),
        "column_audit": column_audit,
        "gender_counts": gender_counts,
        "gender_ratio_pct": gender_ratio,
        "gender_stats": gender_stats,
        "numeric_stats": stats_dict,
        "income_outliers_detail": income_outliers_detail,
        "age_distribution": age_dist,
        "age_40_stats": age_40_stats,
        "correlations": correlations,
    }


def generate_eda_figures(df: pd.DataFrame, output_dir: Optional[Path] = None) -> List[Path]:
    """
    Vẽ và lưu 5 biểu đồ EDA thuần khám phá dữ liệu vào output_dir (docs/images/):
    1. eda_01_univariate_distributions.png: Phân phối Tuổi, Thu nhập và Điểm chi tiêu
    2. eda_02_gender_comparison.png: Cơ cấu và so sánh Thu nhập & Chi tiêu theo Giới tính
    3. eda_03_income_vs_spending_scatter.png: Phân tán Thu nhập vs Điểm chi tiêu theo Giới tính
    4. eda_04_age_vs_spending_trend.png: Xu hướng Điểm chi tiêu theo Độ tuổi
    5. eda_05_correlation_heatmap.png: Ma trận nhiệt tương quan Pearson
    """
    out_dir = Path(output_dir) if output_dir else IMAGES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []
    gender_palette = {"Male": "#3182ce", "Female": "#d53f8c"}

    # 1. eda_01: Phân phối đơn biến (kèm nhãn số trên từng cột)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    cols = [
        ("Age", "#2b6cb0", "Phân phối Độ tuổi (Age)"),
        ("Annual Income (k$)", "#2f855a", "Phân phối Thu nhập (Annual Income)"),
        ("Spending Score (1-100)", "#b83280", "Phân phối Điểm chi tiêu (Spending Score)"),
    ]
    for ax, (col, color, title) in zip(axes, cols):
        sns.histplot(df[col], kde=True, ax=ax, color=color, bins=12, edgecolor="white", alpha=0.72)
        max_h = max((p.get_height() for p in ax.patches), default=1)
        ax.set_ylim(0, max_h * 1.22)
        for patch in ax.patches:
            h = patch.get_height()
            if h > 0:
                ax.text(
                    patch.get_x() + patch.get_width() / 2,
                    h + max_h * 0.02,
                    f"{int(round(h))}",
                    ha="center", va="bottom", fontsize=8, color="#334155",
                )
        mean_val = float(df[col].mean())
        median_val = float(df[col].median())
        ax.axvline(mean_val, color="#e53e3e", linestyle="--", linewidth=1.5, label=f"Trung bình: {mean_val:.1f}")
        ax.axvline(median_val, color="#d69e2e", linestyle=":", linewidth=1.8, label=f"Trung vị: {median_val:.1f}")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylabel("Số lượng khách hàng", fontsize=10)
        ax.legend(loc="upper right", frameon=True, fontsize=9)

    plt.tight_layout()
    p1 = out_dir / "eda_01_univariate_distributions.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. eda_02: So sánh theo Giới tính
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    gender_counts = df["Gender"].value_counts()
    pie_colors = [gender_palette.get(g, "#718096") for g in gender_counts.index]
    axes[0].pie(
        gender_counts,
        labels=[f"{k}\n({v} khách)" for k, v in gender_counts.items()],
        autopct="%1.1f%%", startangle=90, colors=pie_colors,
        wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2),
    )
    axes[0].set_title("Cơ cấu Khách hàng theo Giới tính", fontsize=12, fontweight="bold", pad=10)

    order = ["Male", "Female"]
    for ax, col, title in [
        (axes[1], "Annual Income (k$)", "Thu nhập Hàng năm theo Giới tính"),
        (axes[2], "Spending Score (1-100)", "Điểm Chi tiêu theo Giới tính"),
    ]:
        sns.boxplot(
            x="Gender", y=col, hue="Gender", order=order, data=df, ax=ax,
            palette=gender_palette, width=0.42, legend=False,
        )
        sns.stripplot(x="Gender", y=col, order=order, data=df, ax=ax, color="#1e293b", alpha=0.28, jitter=0.18)
        for idx, g in enumerate(order):
            med = float(df.loc[df["Gender"] == g, col].median())
            ax.text(
                idx, med + (df[col].max() - df[col].min()) * 0.03,
                f"TV: {med:.1f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.85),
            )
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Giới tính", fontsize=10)
        ax.set_ylabel(col, fontsize=10)

    plt.tight_layout()
    p2 = out_dir / "eda_02_gender_comparison.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. eda_03: Biểu đồ phân tán thuần EDA Thu nhập vs Điểm chi tiêu theo Giới tính
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        x="Annual Income (k$)", y="Spending Score (1-100)",
        hue="Gender", style="Gender", data=df,
        palette=gender_palette, s=80, alpha=0.85, ax=ax,
    )
    ax.set_title("Biểu đồ Phân tán: Thu nhập Hàng năm vs Điểm Chi tiêu theo Giới tính", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Thu nhập Hàng năm — Annual Income (k$)", fontsize=11)
    ax.set_ylabel("Điểm Chi tiêu — Spending Score (1-100)", fontsize=11)
    ax.legend(title="Giới tính", frameon=True)

    plt.tight_layout()
    p3 = out_dir / "eda_03_income_vs_spending_scatter.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. eda_04: Xu hướng Độ tuổi vs Điểm chi tiêu
    r_age_spend = float(df["Age"].corr(df["Spending Score (1-100)"]))
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(
        x="Age", y="Spending Score (1-100)",
        hue="Gender", data=df, palette=gender_palette,
        s=70, alpha=0.8, ax=ax,
    )
    sns.regplot(
        x="Age", y="Spending Score (1-100)", data=df,
        scatter=False, ax=ax, color="#4a5568", line_kws={"linestyle": "--", "linewidth": 2},
    )
    ax.axvline(x=40, color="#e53e3e", linestyle=":", linewidth=1.6, label="Mốc 40 tuổi")
    ax.set_title(f"Mối quan hệ Độ tuổi và Điểm Chi tiêu (Pearson r = {r_age_spend:.3f})", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Độ tuổi (Age)", fontsize=11)
    ax.set_ylabel("Spending Score (1-100)", fontsize=11)
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    p4 = out_dir / "eda_04_age_vs_spending_trend.png"
    fig.savefig(p4, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # 5. eda_05: Ma trận nhiệt tương quan Pearson
    fig, ax = plt.subplots(figsize=(7, 6))
    df_corr = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].copy()
    df_corr["Gender_Male"] = (df["Gender"] == "Male").astype(int)
    corr_matrix = df_corr.corr(method="pearson")

    sns.heatmap(
        corr_matrix, annot=True, fmt=".3f", cmap="coolwarm", vmin=-0.5, vmax=0.5,
        linewidths=1, square=True, ax=ax, cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Ma trận Nhiệt Tương quan Tuyến tính (Pearson)", fontsize=12, fontweight="bold", pad=12)

    plt.tight_layout()
    p5 = out_dir / "eda_05_correlation_heatmap.png"
    fig.savefig(p5, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths


def run_eda(raw_path: Optional[Union[str, Path]] = None, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Điều phối toàn bộ chu trình EDA Read-Only: đọc dữ liệu, tính thống kê và xuất 5 biểu đồ."""
    path = Path(raw_path) if raw_path else RAW_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu thô tại: {path}")

    df_raw = pd.read_csv(path)
    summary = compute_eda_summary(df_raw)
    saved_figs = generate_eda_figures(df_raw, output_dir)
    summary["saved_figures"] = [str(p) for p in saved_figs]
    return summary
