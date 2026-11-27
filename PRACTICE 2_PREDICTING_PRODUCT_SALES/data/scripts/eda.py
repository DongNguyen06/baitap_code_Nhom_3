from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def inspect_data_structure(df: pd.DataFrame) -> Dict[str, Any]:
    """Khảo sát cấu trúc tổng quan dữ liệu gốc (kích thước, kiểu dữ liệu, khuyết thiếu, trùng lặp)."""
    n_rows, n_cols = df.shape
    missing_counts = df.isnull().sum().to_dict()
    missing_pct = {k: round(v / max(1, n_rows) * 100, 2) for k, v in missing_counts.items()}

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "nunique": {c: int(df[c].nunique(dropna=True)) for c in df.columns},
        "missing_counts": missing_counts,
        "missing_pct": missing_pct,
        "n_duplicates": int(df.duplicated().sum()),
    }


def get_univariate_stats(df: pd.DataFrame, col: str = "Amount") -> Dict[str, Any]:
    """Tính thống kê mô tả đơn biến trên dữ liệu gốc không trống (mean, median, std, min, max, tứ phân vị)."""
    if col not in df.columns:
        raise KeyError(f"Cột '{col}' không tồn tại trong DataFrame")

    s = pd.to_numeric(df[col], errors="coerce").dropna()
    return {
        "column": col,
        "count": int(len(s)),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "median": float(s.median()),
        "min": float(s.min()),
        "max": float(s.max()),
        "q25": float(s.quantile(0.25)),
        "q75": float(s.quantile(0.75)),
    }


get_amount_univariate_stats = get_univariate_stats


def detect_iqr_outliers(series: pd.Series, k: float = 1.5) -> Dict[str, Any]:
    """Nhận diện giá trị ngoại lai trên chuỗi dữ liệu gốc không trống theo quy tắc IQR."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        raise ValueError("Chuỗi dữ liệu rỗng hoặc không chứa giá trị số hợp lệ")

    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr

    mask_low = s < lower
    mask_high = s > upper
    mask = mask_low | mask_high
    outliers = s[mask]
    n_total = int(len(s))

    return {
        "column": series.name,
        "n_total": n_total,
        "k": float(k),
        "q1": q1,
        "q3": q3,
        "iqr": float(iqr),
        "lower_bound": float(lower),
        "upper_bound": float(upper),
        "n_outliers": int(mask.sum()),
        "outlier_pct": round(float(mask.sum()) / n_total * 100, 2),
        "n_lower_outliers": int(mask_low.sum()),
        "n_upper_outliers": int(mask_high.sum()),
        "outlier_min": float(outliers.min()) if len(outliers) else None,
        "outlier_max": float(outliers.max()) if len(outliers) else None,
        "outlier_index": outliers.index.tolist(),
    }


detect_sales_outliers_iqr = detect_iqr_outliers


def _build_group_series(data: pd.DataFrame, col: str) -> pd.Series:
    """Lấy chuỗi phân nhóm thuần dữ liệu gốc (chỉ gắn nhãn hiển thị '(Trống)' hoặc có/trống mã KM để đọc)."""
    if col == "promotion-ids":
        return np.where(data[col].notna(), "Có mã khuyến mãi", "Không có mã (Trống)")
    if pd.api.types.is_bool_dtype(data[col]):
        return data[col].map({True: "True (B2B)", False: "False (Khách lẻ)"})
    return data[col].fillna("(Trống)").astype(str)


def get_bivariate_analysis(
    df: pd.DataFrame,
    target: str = "Amount",
    cat_cols: Optional[List[str]] = None,
    top_n_states: int = 10,
) -> Dict[str, Any]:
    """
    Phân tích quan hệ hai biến trên dữ liệu gốc (Amount không trống) cho toàn bộ 8 cột phân loại gốc:
    Category, Size, ship-state, promotion-ids (có/trống), Fulfilment, ship-service-level, Courier Status, B2B.
    """
    if target not in df.columns:
        raise KeyError(f"Cột '{target}' không tồn tại trong DataFrame")

    data = df.copy()
    data[target] = pd.to_numeric(data[target], errors="coerce")
    data = data.dropna(subset=[target])

    if cat_cols is None:
        cat_cols = [
            "Category",
            "ship-state",
            "promotion-ids",
            "Size",
            "ship-service-level",
            "Courier Status",
            "B2B",
            "Fulfilment",
        ]
    cat_cols = [c for c in cat_cols if c in data.columns]
    if not cat_cols:
        raise KeyError("Không tìm thấy biến phân loại nào để phân tích")

    y = data[target]
    y_mean = float(y.mean())
    ss_total = float(((y - y_mean) ** 2).sum())

    result: Dict[str, Any] = {}
    eta: Dict[str, float] = {}

    for col in cat_cols:
        group_key = pd.Series(_build_group_series(data, col), index=data.index, name=col)
        grp = data.groupby(group_key, dropna=False)[target]

        table = grp.agg(count="count", mean="mean", median="median", std="std", total="sum").reset_index()
        total_sum = float(table["total"].sum()) or 1.0
        table["share_pct"] = (table["total"] / total_sum * 100).round(2)
        stat_cols = ["mean", "median", "std", "total"]
        table[stat_cols] = table[stat_cols].round(2)
        table = table.sort_values("total", ascending=False).reset_index(drop=True)
        if col == "ship-state":
            table = table[table[col] != "(Trống)"].head(top_n_states).reset_index(drop=True)

        stat_key = f"{col.lower().replace('-', '_').replace(' ', '_')}_stats"
        result[stat_key] = table
        result[col] = table

        if ss_total == 0:
            eta[col] = 0.0
        else:
            ss_between = float((grp.count() * (grp.mean() - y_mean) ** 2).sum())
            eta[col] = round(ss_between / ss_total, 4)

    result["eta_squared"] = dict(sorted(eta.items(), key=lambda x: x[1], reverse=True))
    result["ranking"] = list(result["eta_squared"].keys())

    if "Qty" in data.columns:
        qty = pd.to_numeric(data["Qty"], errors="coerce")
        ok = qty.notna()
        result["numeric_corr"] = {
            "Qty_vs_target_pearson": round(float(qty[ok].corr(y[ok])), 4),
            "Qty_vs_target_spearman": round(float(qty[ok].corr(y[ok], method="spearman")), 4),
        }

    return result


analyze_bivariate_sales = get_bivariate_analysis


# -----------------------------------------------------------------------------
# CÁC HÀM TRỰC QUAN HÓA DỮ LIỆU EDA (100% NGUYÊN BẢN DỮ LIỆU GỐC)
# -----------------------------------------------------------------------------
def plot_amount_distribution(df: pd.DataFrame, save_path=None) -> Any:
    """Trực quan hóa phân phối biến mục tiêu Amount gốc (tuyệt đối chưa biến đổi log ở EDA)."""
    s = pd.to_numeric(df["Amount"], errors="coerce").dropna()
    mean_val = float(s.mean())
    median_val = float(s.median())
    n_zero = int((s == 0).sum())

    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.histplot(s, bins=60, kde=True, ax=ax, color="#2563eb", alpha=0.7)
    ax.axvline(mean_val, color="#dc2626", linestyle="--", linewidth=1.8, label=f"Trung bình: {mean_val:.2f} INR")
    ax.axvline(median_val, color="#059669", linestyle="-.", linewidth=1.8, label=f"Trung vị: {median_val:.2f} INR")
    ax.set_title(
        f"Phân Phối Doanh Số Gốc Amount (N = {len(s):,} đơn có giá trị | {n_zero:,} đơn = 0 INR)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Amount gốc (INR)")
    ax.set_ylabel("Số lượng đơn hàng")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path
    return fig


def plot_bivariate_category_fulfilment(df: pd.DataFrame, save_path=None) -> Any:
    """
    Trực quan hóa đầy đủ quan hệ các cột phân loại gốc với doanh số đơn (Amount):
    - Trái: Doanh số trung bình (Mean INR) theo 9 ngành hàng (Category).
    - Phải: Xếp hạng mức độ phân tách giá trị đơn (η²) của toàn bộ 8 cột phân loại gốc.
    """
    res = get_bivariate_analysis(df, target="Amount")
    cat_df = res.get("category_stats", pd.DataFrame()).sort_values("mean", ascending=True)
    eta_dict = res.get("eta_squared", {})

    y_overall_mean = float(pd.to_numeric(df["Amount"], errors="coerce").dropna().mean())

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    # Panel trái: Doanh số trung bình theo 9 ngành hàng
    bars_cat = axes[0].barh(cat_df["Category"], cat_df["mean"], color="#2563eb", height=0.65)
    axes[0].axvline(
        y_overall_mean,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=f"TB toàn tập: {y_overall_mean:.1f} INR",
    )
    axes[0].set_title("Doanh Số Trung Bình Mỗi Đơn Theo 9 Ngành Hàng (Category)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Doanh số trung bình (INR)")
    axes[0].set_xlim(0, float(cat_df["mean"].max()) * 1.18)
    axes[0].grid(True, axis="x", linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right", frameon=True)
    for bar in bars_cat:
        w = bar.get_width()
        axes[0].annotate(
            f"{w:.1f}",
            (w, bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    # Panel phải: Xếp hạng mức phân tách giá trị đơn (η²) của cả 8 cột phân loại gốc
    label_map = {
        "Category": "Category",
        "promotion-ids": "promotion-ids\n(có/trống)",
        "ship-state": "ship-state",
        "Size": "Size",
        "ship-service-level": "ship-service-level",
        "Courier Status": "Courier Status",
        "B2B": "B2B",
        "Fulfilment": "Fulfilment",
    }
    eta_items = list(reversed(list(eta_dict.items())))
    eta_labels = [label_map.get(k, k) for k, _ in eta_items]
    eta_vals = [v * 100.0 for _, v in eta_items]  # Đổi sang % phương sai giải thích cho trực quan
    eta_colors = ["#059669" if v >= 0.5 else "#94a3b8" for v in eta_vals]

    bars_eta = axes[1].barh(eta_labels, eta_vals, color=eta_colors, height=0.65)
    axes[1].set_title("Mức Phân Tách Doanh Số Đơn (η² %) Của Cả 8 Cột Phân Loại Gốc", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Tỷ lệ phương sai Amount giải thích được — η² (%)")
    axes[1].set_xlim(0, max(eta_vals) * 1.24 if eta_vals else 1.0)
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.4)
    for bar in bars_eta:
        w = bar.get_width()
        axes[1].annotate(
            f"{w:.2f}%",
            (w, bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path
    return fig


def plot_outliers_boxplot(df: pd.DataFrame, save_path=None) -> Any:
    """Trực quan hóa quét ngoại lai bằng biểu đồ Boxplot IQR trên dữ liệu Amount gốc không trống."""
    s = pd.to_numeric(df["Amount"], errors="coerce").dropna()
    outliers_info = detect_iqr_outliers(s)

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    sns.boxplot(
        x=s,
        ax=ax,
        color="#93c5fd",
        flierprops={"marker": "o", "markersize": 2.2, "alpha": 0.3, "markerfacecolor": "#ef4444"},
    )
    ax.axvline(
        outliers_info["upper_bound"],
        color="#dc2626",
        linestyle="--",
        linewidth=1.6,
        label=f"Ngưỡng ngoại lai trên IQR: {outliers_info['upper_bound']:,.1f} INR",
    )
    ax.set_title(
        f"Biểu Đồ Hộp Quét Ngoại Lai Doanh Số Gốc (Q1={outliers_info['q1']:.0f}, Q3={outliers_info['q3']:.0f}, IQR={outliers_info['iqr']:.0f} INR)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Amount gốc (INR)")
    ax.legend(frameon=True)

    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path
    return fig


def plot_temporal_sales_trend(df: pd.DataFrame, save_path=None) -> Any:
    """Biểu đồ xu hướng doanh số gốc theo Tháng và theo 7 Ngày trong tuần từ cột Date gốc."""
    data = df.copy()
    data["Amount"] = pd.to_numeric(data["Amount"], errors="coerce")
    data = data.dropna(subset=["Amount"])

    dates = pd.to_datetime(data["Date"], format="mixed", errors="coerce")
    data["_Month"] = dates.dt.strftime("%B")
    data["_DayName"] = dates.dt.day_name()

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5))

    # 1. Tổng doanh thu & TB mỗi đơn theo 3 tháng đủ ngày (April, May, June)
    month_order = ["April", "May", "June"]
    month_grp = data.groupby("_Month")["Amount"].agg(total="sum", mean="mean")
    month_grp = month_grp.reindex([m for m in month_order if m in month_grp.index])
    month_totals_m = month_grp["total"] / 1e6

    axes[0].plot(month_totals_m.index, month_totals_m.values, marker="o", linewidth=2.5, markersize=8, color="#2563eb")
    axes[0].set_title("Xu Hướng Doanh Số Gốc Theo Tháng (Tháng 4–6/2022)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Tháng (chưa gộp 1 ngày lẻ 31/03)")
    axes[0].set_ylabel("Tổng Doanh Thu (Triệu INR)")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].margins(x=0.18)
    axes[0].set_ylim(float(month_totals_m.min()) * 0.88, float(month_totals_m.max()) * 1.14)
    for m_lbl, tot_m, mean_m in zip(month_totals_m.index, month_totals_m.values, month_grp["mean"].values):
        axes[0].annotate(
            f"{tot_m:.2f}M\n(TB: {mean_m:.1f} INR)",
            (m_lbl, tot_m),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # 2. Doanh số trung bình theo 7 ngày trong tuần (để kiểm chứng có cần tách thứ hay không)
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_sales = data.groupby("_DayName")["Amount"].mean()
    day_sales = day_sales.reindex([d for d in day_order if d in day_sales.index])
    overall_mean = float(data["Amount"].mean())
    colors = ["#3b82f6" if d not in ["Saturday", "Sunday"] else "#f59e0b" for d in day_sales.index]

    bars_day = axes[1].bar(day_sales.index, day_sales.values, color=colors, width=0.6)
    axes[1].axhline(overall_mean, color="#dc2626", linestyle="--", linewidth=1.4, label=f"TB chung: {overall_mean:.1f} INR")
    axes[1].set_title("Doanh Số Trung Bình Theo 7 Ngày Trong Tuần (Phẳng Lì)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Ngày Trong Tuần (đọc từ cột Date gốc)")
    axes[1].set_ylabel("Doanh Số Trung Bình (INR)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set_ylim(0, float(day_sales.max()) * 1.18)
    axes[1].legend(loc="lower right", frameon=True)
    for bar in bars_day:
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.1f}",
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path
    return fig


def plot_geographic_sales_distribution(df: pd.DataFrame, save_path=None) -> Any:
    """Biểu đồ phân bổ tổng doanh thu theo Top 10 bang nhận hàng (ship-state gốc)."""
    data = df.copy()
    data["Amount"] = pd.to_numeric(data["Amount"], errors="coerce")
    data = data.dropna(subset=["Amount", "ship-state"])
    state_sales = data.groupby("ship-state")["Amount"].agg(["count", "sum"]).reset_index()
    state_sales["total_m"] = state_sales["sum"] / 1e6
    state_sales = state_sales.sort_values("total_m", ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars = ax.barh(state_sales["ship-state"][::-1], state_sales["total_m"][::-1], color="#3b82f6", height=0.65)
    ax.set_title("Top 10 Bang Có Doanh Thu Cao Nhất (Cột ship-state Gốc)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Tổng Doanh Thu (Triệu INR)", fontsize=11)
    ax.set_ylabel("Bang Nhận Hàng (ship-state)", fontsize=11)
    ax.set_xlim(0, float(state_sales["total_m"].max()) * 1.16)
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)

    for bar in bars:
        w = bar.get_width()
        ax.annotate(
            f"{w:.1f}M",
            (w, bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )

    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, save_path=None) -> Any:
    """
    Trực quan hóa thuần các biến số/nhị phân GỐC có ý nghĩa định lượng (tuyệt đối không tự tạo cột mới ở EDA):
    - Trái: Ma trận tương quan Pearson 3×3 của đúng 3 cột gốc (Qty, B2B, Amount).
    - Phải: Phân bố giá trị gốc của cột Qty (phát hiện 12,807 đơn Qty = 0 và đa số Qty = 1).
    """
    num_df = pd.DataFrame({
        "Qty": pd.to_numeric(df["Qty"], errors="coerce"),
        "B2B": df["B2B"].astype(int),
        "Amount": pd.to_numeric(df["Amount"], errors="coerce"),
    })
    corr = num_df.corr(method="pearson")

    qty_series = pd.to_numeric(df["Qty"], errors="coerce").dropna().astype(int)
    qty_bins = pd.Series({
        "Qty = 0\n(Lỗi/Hủy)": int((qty_series == 0).sum()),
        "Qty = 1": int((qty_series == 1).sum()),
        "Qty = 2": int((qty_series == 2).sum()),
        "Qty >= 3": int((qty_series >= 3).sum()),
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Panel trái: Ma trận tương quan 3x3 thuần gốc
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        cbar=True,
        ax=axes[0],
        vmin=-1,
        vmax=1,
        linewidths=0.8,
        annot_kws={"size": 12, "weight": "bold"},
    )
    axes[0].set_title("Tương Quan Pearson 3 Biến Số/Nhị Phân Gốc\n(Qty, B2B, Amount)", fontsize=11.5, fontweight="bold", pad=10)

    # Panel phải: Phân bố Qty gốc
    bar_colors = ["#ef4444", "#2563eb", "#059669", "#d97706"]
    bars_q = axes[1].bar(qty_bins.index, qty_bins.values, color=bar_colors, width=0.55)
    axes[1].set_title("Phân Bố Số Lượng Đặt Mua Gốc (Qty — 128,975 Đơn)", fontsize=11.5, fontweight="bold", pad=10)
    axes[1].set_ylabel("Số lượng đơn hàng")
    axes[1].set_ylim(0, float(qty_bins.max()) * 1.18)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
    total_q = max(1, int(len(qty_series)))
    for bar in bars_q:
        h = bar.get_height()
        pct = h / total_q * 100.0
        axes[1].annotate(
            f"{int(h):,}\n({pct:.2f}%)",
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path
    return fig
