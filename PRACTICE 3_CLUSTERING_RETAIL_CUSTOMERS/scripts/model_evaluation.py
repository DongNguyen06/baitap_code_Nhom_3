"""
Module: model_evaluation.py
Dự án: Practice 3 — Phân cụm khách hàng bán lẻ (Nhóm 3)
Mục tiêu: Đánh giá 3 mô hình gom cụm bằng 3 độ đo nội tại (Silhouette, DBI, CH),
tự động nhận diện 5 phân khúc khách hàng (Persona) từ tọa độ (Thu nhập TB, Chi tiêu TB),
và xuất 4 biểu đồ đánh giá chuyên sâu (Elbow/Silhouette, 2D K-Means, Dendrogram, DBSCAN).
"""

from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import json
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Chế độ headless không mở popup GUI
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, silhouette_samples

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.feature_engineering import prepare_clustering_features
from data.scripts.data_preprocessing import load_raw_data, clean_customer_data

SAVED_MODELS_DIR = BASE_DIR / "models" / "saved_models"
IMAGES_DIR = BASE_DIR / "docs" / "images"

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def classify_persona(mean_income: float, mean_spending: float) -> Dict[str, str]:
    """Nhận diện tự động phân khúc Persona và chiến lược bán lẻ từ (Thu nhập TB, Chi tiêu TB)."""
    if mean_income >= 70 and mean_spending >= 60:
        return {
            "code": "vip",
            "name": "Khách hàng VIP (Target)",
            "color": "#16a34a",
            "strategy": "Thu nhập cao và chi tiêu mạnh. Chăm sóc đặc quyền VIP, ưu tiên giới thiệu sản phẩm cao cấp và cá nhân hóa ưu đãi.",
        }
    if mean_income >= 70 and mean_spending <= 40:
        return {
            "code": "careful",
            "name": "Cẩn trọng / Giữ tiền (Careful)",
            "color": "#2563eb",
            "strategy": "Thu nhập cao nhưng chi tiêu thấp. Tập trung quảng bá chất lượng, độ bền, bảo hành dài hạn và ưu đãi hoàn tiền giá trị cao.",
        }
    if mean_income <= 40 and mean_spending >= 60:
        return {
            "code": "spenders",
            "name": "Tiêu xài Tự do (Spenders)",
            "color": "#ea580c",
            "strategy": "Thu nhập thấp nhưng chi tiêu mạnh (nhóm trẻ). Đẩy mạnh sản phẩm theo xu hướng, flash sales, combo ưu đãi và truyền thông mạng xã hội.",
        }
    if mean_income <= 40 and mean_spending <= 40:
        return {
            "code": "sensible",
            "name": "Khách hàng Tiết kiệm (Sensible)",
            "color": "#9333ea",
            "strategy": "Thu nhập thấp và chi tiêu dè dặt. Tập trung mặt hàng thiết yếu giá hợp lý, gói tiết kiệm và tích điểm đổi nhu yếu phẩm.",
        }
    return {
        "code": "standard",
        "name": "Khách hàng Tiêu chuẩn (Standard)",
        "color": "#64748b",
        "strategy": "Thu nhập và chi tiêu ở mức trung bình (nhóm đông nhất). Duy trì khuyến mãi định kỳ, thẻ thành viên và dịch vụ chăm sóc ổn định.",
    }


def build_persona_map(df_clean: pd.DataFrame, labels: np.ndarray) -> Dict[int, Dict[str, str]]:
    """
    Tự động xây dựng bảng ánh xạ {cluster_id: persona_info} dựa trên trung bình
    Annual_Income_k$ và Spending_Score của từng cụm — không gán cứng theo số thứ tự cụm.
    """
    persona_map: Dict[int, Dict[str, str]] = {}
    for c in sorted(int(x) for x in np.unique(labels)):
        if c == -1:
            persona_map[c] = {
                "code": "noise",
                "name": "Điểm Nhiễu / Dị biệt (Outliers)",
                "color": "#111827",
                "strategy": "Khách hàng có hành vi tách biệt vùng mật độ chung, cần phân tích riêng lẻ.",
            }
            continue
        sub = df_clean.loc[labels == c]
        persona_map[c] = classify_persona(
            float(sub["Annual_Income_k$"].mean()),
            float(sub["Spending_Score"].mean()),
        )
    return persona_map


def compute_dendrogram_cut_threshold(linkage_matrix: np.ndarray, n_clusters: int) -> float:
    """Tính ngưỡng khoảng cách cắt ngang cây Dendrogram để thu được đúng n_clusters cụm."""
    n_merges = len(linkage_matrix)
    cut_idx = n_merges - n_clusters
    if 0 <= cut_idx < n_merges - 1:
        return float((linkage_matrix[cut_idx, 2] + linkage_matrix[cut_idx + 1, 2]) / 2.0)
    return float(linkage_matrix[max(0, min(cut_idx, n_merges - 1)), 2])


def compute_clustering_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    model_name: str = "Clustering Model",
) -> Dict[str, Any]:
    """Tính 3 độ đo nội tại (Silhouette, Davies-Bouldin, Calinski-Harabasz) và Silhouette từng cụm."""
    unique_labels = [int(l) for l in np.unique(labels) if l != -1]
    n_clusters = len(unique_labels)
    n_noise = int(np.sum(labels == -1))

    valid_mask = labels != -1
    n_valid = int(np.sum(valid_mask))
    if n_clusters >= 2 and n_valid > n_clusters:
        sil = float(silhouette_score(X[valid_mask], labels[valid_mask]))
        db = float(davies_bouldin_score(X[valid_mask], labels[valid_mask]))
        ch = float(calinski_harabasz_score(X[valid_mask], labels[valid_mask]))

        sample_sil = silhouette_samples(X[valid_mask], labels[valid_mask])
        cluster_sil: Dict[int, float] = {}
        for c in unique_labels:
            c_scores = sample_sil[labels[valid_mask] == c]
            cluster_sil[c] = round(float(np.mean(c_scores)), 4)
    else:
        sil, db, ch = 0.0, 0.0, 0.0
        cluster_sil = {}

    return {
        "model_name": model_name,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "n_valid_samples": n_valid,
        "silhouette_score": round(sil, 4),
        "davies_bouldin_index": round(db, 4),
        "calinski_harabasz_score": round(ch, 4),
        "cluster_silhouette": cluster_sil,
    }


def profile_customer_segments(df_clean: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Lập bảng hồ sơ định lượng và chiến lược bán lẻ cho từng phân khúc (nhận diện tự động)."""
    df_prof = df_clean.copy()
    df_prof["Cluster"] = labels
    persona_map = build_persona_map(df_clean, labels)

    records = []
    total_customers = len(df_prof)

    for c in sorted(int(x) for x in df_prof["Cluster"].unique()):
        meta = persona_map[c]
        sub = df_prof[df_prof["Cluster"] == c]
        count = len(sub)
        pct = round(count / total_customers * 100, 1)

        records.append({
            "Cluster": c,
            "Mã nhóm": meta["code"],
            "Tên phân khúc (Persona)": meta["name"],
            "Số lượng": count,
            "Tỷ lệ (%)": f"{pct}%",
            "Thu nhập TB (k$)": round(float(sub["Annual_Income_k$"].mean()), 1),
            "Chi tiêu TB": round(float(sub["Spending_Score"].mean()), 1),
            "Tuổi TB": round(float(sub["Age"].mean()), 1),
            "Tỷ lệ Nữ": f"{round(float((sub['Gender'] == 'Female').mean() * 100), 1)}%",
            "Chiến lược Bán lẻ": meta["strategy"],
        })

    return pd.DataFrame(records)


def generate_evaluation_figures(
    df_clean: pd.DataFrame,
    X_scaled: np.ndarray,
    km_model: Any,
    hc_model: Any,
    db_model: Any,
    metadata: Dict[str, Any],
    output_dir: Optional[Path] = None,
) -> Tuple[List[Path], float]:
    """
    Vẽ và lưu 4 biểu đồ đánh giá chuyên sâu vào docs/images/:
    1. model_01_optimal_k_selection.png: Elbow (WCSS) & Silhouette Score chọn K tối ưu.
    2. model_02_kmeans_clusters_2d.png: Bản đồ phân cụm 2D K-Means kèm 5 tâm cụm và nhãn Persona tự động.
    3. model_03_hierarchical_dendrogram.png: Cây phân cấp Dendrogram với đường cắt động tại K tối ưu.
    4. model_04_dbscan_density_clusters.png: Bản đồ phân cụm mật độ DBSCAN tách rõ điểm nhiễu (-1).
    """
    out_dir = Path(output_dir) if output_dir else IMAGES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    optimal_k = int(metadata.get("optimal_k", getattr(km_model, "n_clusters", 5)))
    elbow_dict = metadata.get("elbow_wcss", {})
    sil_dict = metadata.get("silhouette_by_k", {})

    k_vals = sorted(int(k) for k in elbow_dict.keys())
    wcss_vals = [float(elbow_dict.get(str(k), elbow_dict.get(k, 0.0))) for k in k_vals]
    sil_vals = [float(sil_dict.get(str(k), sil_dict.get(k, 0.0))) for k in k_vals]

    opt_wcss = float(elbow_dict.get(str(optimal_k), elbow_dict.get(optimal_k, 0.0)))
    opt_sil = float(sil_dict.get(str(optimal_k), sil_dict.get(optimal_k, 0.0)))

    # 1. model_01: Đồ thị kép Elbow (WCSS) & Silhouette Score
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(k_vals, wcss_vals, marker="o", color="#2563eb", linewidth=2.2, markersize=7)
    ax1.axvline(x=optimal_k, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Điểm khuỷu tay tối ưu: K={optimal_k}")
    ax1.scatter([optimal_k], [opt_wcss], color="#dc2626", s=120, zorder=5)
    ax1.set_ylim(0, max(wcss_vals) * 1.15)
    for k_i, w_i in zip(k_vals, wcss_vals):
        ax1.annotate(f"{w_i:.1f}", (k_i, w_i), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1e293b")
    ax1.set_title("1. Phương pháp Khuỷu tay (Elbow Method — WCSS)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Số lượng cụm K", fontsize=11)
    ax1.set_ylabel("Tổng phương sai nội cụm (WCSS / Inertia)", fontsize=11)
    ax1.set_xticks(k_vals)
    ax1.legend(loc="upper right", frameon=True)

    ax2.plot(k_vals, sil_vals, marker="s", color="#16a34a", linewidth=2.2, markersize=7)
    ax2.axvline(x=optimal_k, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Đỉnh cực đại: K={optimal_k} ({opt_sil:.4f})")
    ax2.scatter([optimal_k], [opt_sil], color="#dc2626", s=120, zorder=5)
    ax2.set_ylim(min(sil_vals) - 0.05, max(sil_vals) + 0.06)
    for k_i, s_i in zip(k_vals, sil_vals):
        ax2.annotate(f"{s_i:.3f}", (k_i, s_i), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1e293b")
    ax2.set_title("2. Hệ số Silhouette Score theo số cụm K", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Số lượng cụm K", fontsize=11)
    ax2.set_ylabel("Silhouette Score trung bình", fontsize=11)
    ax2.set_xticks(k_vals)
    ax2.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    p1 = out_dir / "model_01_optimal_k_selection.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. model_02: Phân cụm K-Means 2D (nhãn & màu tự động từ build_persona_map)
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    labels_km = km_model.labels_
    persona_map = build_persona_map(df_clean, labels_km)

    for c in sorted(persona_map.keys()):
        mask = labels_km == c
        meta = persona_map[c]
        ax.scatter(
            df_clean.loc[mask, "Annual_Income_k$"],
            df_clean.loc[mask, "Spending_Score"],
            c=meta["color"], s=75, alpha=0.85, edgecolors="white", linewidth=0.8,
            label=f"Cụm {c}: {meta['name']} ({int(np.sum(mask))} khách)",
        )

    scaler = joblib.load(SAVED_MODELS_DIR / "preprocessor.joblib")
    centers_original = scaler.inverse_transform(km_model.cluster_centers_)
    ax.scatter(
        centers_original[:, 0], centers_original[:, 1],
        c="#dc2626", s=260, marker="*", edgecolors="black", linewidth=1.3,
        label="Tâm cụm (Centroids)", zorder=6,
    )

    ax.set_title(f"Bản đồ Phân cụm Khách hàng 2D (K-Means Scratch — K={optimal_k})", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Thu nhập Hàng năm — Annual Income (k$)", fontsize=11)
    ax.set_ylabel("Điểm Chi tiêu — Spending Score (1-100)", fontsize=11)
    ax.legend(title="5 Phân khúc Khách hàng", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

    plt.tight_layout()
    p2 = out_dir / "model_02_kmeans_clusters_2d.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. model_03: Biểu đồ cây Dendrogram (Hierarchical Clustering)
    fig, ax = plt.subplots(figsize=(13, 6))
    Z = hc_model.linkage_matrix_
    cut_threshold = compute_dendrogram_cut_threshold(Z, optimal_k)

    dendrogram(
        Z, ax=ax,
        truncate_mode="lastp", p=30,
        leaf_rotation=90, leaf_font_size=9,
        color_threshold=cut_threshold,
    )
    ax.axhline(
        y=cut_threshold, color="#dc2626", linestyle="--", linewidth=1.8,
        label=f"Đường cắt lát K={optimal_k} (Ngưỡng dist: {cut_threshold:.2f})",
    )
    linkage_name = getattr(hc_model, "linkage", "ward").capitalize()
    ax.set_title(f"Biểu đồ Cây Phân cấp Thứ bậc (Dendrogram — {linkage_name} Linkage Scratch)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Nhánh khách hàng / Cụm con (Sample Clusters)", fontsize=11)
    ax.set_ylabel(f"Khoảng cách Liên kết {linkage_name}", fontsize=11)
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    p3 = out_dir / "model_03_hierarchical_dendrogram.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. model_04: Biểu đồ phân cụm mật độ DBSCAN (dấu X đen đậm tách biệt hẳn các cụm màu)
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    labels_db = db_model.labels_
    unique_db_labels = sorted(int(x) for x in set(labels_db))
    valid_db_clusters = [c for c in unique_db_labels if c != -1]
    db_palette = sns.color_palette("Set2", max(len(valid_db_clusters), 1))

    for c in unique_db_labels:
        mask = labels_db == c
        if c == -1:
            ax.scatter(
                df_clean.loc[mask, "Annual_Income_k$"],
                df_clean.loc[mask, "Spending_Score"],
                c="#111827", marker="X", s=85, linewidth=1.2,
                label=f"Điểm Nhiễu / Ngoại lai (Noise: {int(np.sum(mask))} khách)", zorder=5,
            )
        else:
            color_idx = valid_db_clusters.index(c)
            ax.scatter(
                df_clean.loc[mask, "Annual_Income_k$"],
                df_clean.loc[mask, "Spending_Score"],
                color=db_palette[color_idx], s=75, alpha=0.9, edgecolors="white", linewidth=0.8,
                label=f"Cụm mật độ {c} ({int(np.sum(mask))} khách)",
            )

    ax.set_title(f"Bản đồ Phân cụm Mật độ DBSCAN Scratch (eps={db_model.eps}, min_samples={db_model.min_samples})", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Thu nhập Hàng năm — Annual Income (k$)", fontsize=11)
    ax.set_ylabel("Điểm Chi tiêu — Spending Score (1-100)", fontsize=11)
    ax.legend(title="Cụm Mật độ & Điểm Nhiễu", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

    plt.tight_layout()
    p4 = out_dir / "model_04_dbscan_density_clusters.png"
    fig.savefig(p4, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    return saved_paths, cut_threshold


def evaluate_clustering(
    save_figures: bool = True,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Điều phối toàn bộ Chặng 4: tính 3 độ đo, lập hồ sơ 5 Persona và xuất 4 biểu đồ."""
    df_raw = load_raw_data()
    df_clean, _ = clean_customer_data(df_raw)
    X_scaled, _, _ = prepare_clustering_features(feature_set="2d")

    km_model = joblib.load(SAVED_MODELS_DIR / "kmeans_model.joblib")
    db_model = joblib.load(SAVED_MODELS_DIR / "dbscan_model.joblib")
    hc_model = joblib.load(SAVED_MODELS_DIR / "hierarchical_model.joblib")

    with open(SAVED_MODELS_DIR / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    optimal_k = int(metadata.get("optimal_k", getattr(km_model, "n_clusters", 5)))
    best_model_name = str(metadata.get("best_model", "kmeans"))

    metrics_km = compute_clustering_metrics(X_scaled, km_model.labels_, model_name="K-Means (Scratch)")
    metrics_hc = compute_clustering_metrics(X_scaled, hc_model.labels_, model_name="Hierarchical (Scratch)")
    metrics_db = compute_clustering_metrics(X_scaled, db_model.labels_, model_name="DBSCAN (Scratch)")

    best_labels = km_model.labels_ if best_model_name == "kmeans" else hc_model.labels_
    df_profile = profile_customer_segments(df_clean, best_labels)

    cut_threshold = compute_dendrogram_cut_threshold(hc_model.linkage_matrix_, optimal_k)
    saved_figs: List[Path] = []
    if save_figures:
        saved_figs, cut_threshold = generate_evaluation_figures(
            df_clean=df_clean,
            X_scaled=X_scaled,
            km_model=km_model,
            hc_model=hc_model,
            db_model=db_model,
            metadata=metadata,
            output_dir=output_dir,
        )

    return {
        "best_model_name": best_model_name,
        "optimal_k": optimal_k,
        "dendrogram_cut_threshold": round(cut_threshold, 4),
        "metrics_kmeans": metrics_km,
        "metrics_hierarchical": metrics_hc,
        "metrics_dbscan": metrics_db,
        "segment_profile": df_profile.to_dict(orient="records"),
        "saved_figures": [str(p) for p in saved_figs],
    }
