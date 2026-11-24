"""
Module: model_training.py
Dự án: Practice 3 — Phân cụm khách hàng bán lẻ (Nhóm 3)
Mục tiêu: Huấn luyện 3 mô hình gom cụm Scratch (K-Means, Hierarchical, DBSCAN),
thử nghiệm siêu tham số với đủ 3 độ đo nội tại (Silhouette, DBI, CH) cho mọi bước quét
(K=2..10 kèm Elbow, 3 phép liên kết Hierarchical, lưới DBSCAN, khảo sát 2D/3D/4D cho cả 3 mô hình)
và lưu trữ mô hình + metadata.json vào models/saved_models/.
"""

from pathlib import Path
from typing import Dict, Any, Optional, List, Sequence
import json
import sys
import joblib
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models.algorithms.k_means import KMeansClustering
from models.algorithms.dbscan import DBSCANClustering
from models.algorithms.hierarchical import HierarchicalClustering
from scripts.feature_engineering import prepare_clustering_features

SAVED_MODELS_DIR = BASE_DIR / "models" / "saved_models"


def _compute_three_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Tính đồng thời 3 độ đo nội tại (Silhouette, Davies-Bouldin, Calinski-Harabasz) trên các mẫu hợp lệ."""
    valid_mask = labels != -1
    valid_labels = labels[valid_mask]
    n_clusters = len(set(int(x) for x in valid_labels))
    if n_clusters >= 2 and int(np.sum(valid_mask)) > n_clusters:
        return {
            "silhouette": round(float(silhouette_score(X[valid_mask], valid_labels)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(X[valid_mask], valid_labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X[valid_mask], valid_labels)), 4),
        }
    return {"silhouette": -1.0, "davies_bouldin": 0.0, "calinski_harabasz": 0.0}


def scan_kmeans_k(
    X: np.ndarray,
    k_range: range = range(2, 11),
    n_init: int = 10,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Quét K từ 2 đến 10 cho K-Means, trả về WCSS (Elbow) cùng đủ 3 độ đo nội tại (Sil, DBI, CH)."""
    rows: List[Dict[str, Any]] = []
    for k in k_range:
        km = KMeansClustering(n_clusters=k, n_init=n_init, random_state=random_state)
        labels = km.fit_predict(X)
        m3 = _compute_three_metrics(X, labels)
        rows.append({
            "k": int(k),
            "wcss": round(float(km.inertia_), 4),
            "silhouette": m3["silhouette"],
            "davies_bouldin": m3["davies_bouldin"],
            "calinski_harabasz": m3["calinski_harabasz"],
        })
    return rows


def find_optimal_k_elbow(
    X: np.ndarray,
    k_range: range = range(2, 11),
    n_init: int = 10,
    random_state: int = 42,
) -> Dict[int, float]:
    """Tính WCSS (Inertia) cho từng giá trị K để vẽ đường cong Elbow."""
    return {row["k"]: row["wcss"] for row in scan_kmeans_k(X, k_range=k_range, n_init=n_init, random_state=random_state)}


def find_optimal_k_silhouette(
    X: np.ndarray,
    k_range: range = range(2, 11),
    algorithm: str = "kmeans",
    n_init: int = 10,
    random_state: int = 42,
) -> Dict[int, float]:
    """Tính Silhouette Score trung bình cho từng giá trị K."""
    if algorithm == "kmeans":
        return {row["k"]: row["silhouette"] for row in scan_kmeans_k(X, k_range=k_range, n_init=n_init, random_state=random_state)}
    if algorithm == "hierarchical":
        sil_scores: Dict[int, float] = {}
        for k in k_range:
            labels = HierarchicalClustering(n_clusters=k, linkage="ward").fit_predict(X)
            sil_scores[k] = round(float(silhouette_score(X, labels)), 4)
        return sil_scores
    raise ValueError(f"Thuật toán '{algorithm}' không hỗ trợ quét K (chỉ dùng 'kmeans' hoặc 'hierarchical').")


def tune_hierarchical_linkage(
    X: np.ndarray,
    n_clusters: int = 5,
    linkages: Sequence[str] = ("ward", "complete", "average"),
) -> Dict[str, Any]:
    """Thử nghiệm 3 phép liên kết (ward, complete, average) với đủ 3 độ đo và chọn phép tối ưu."""
    results: List[Dict[str, Any]] = []
    fitted_models: Dict[str, HierarchicalClustering] = {}

    for lk in linkages:
        hc = HierarchicalClustering(n_clusters=n_clusters, linkage=lk)
        labels = hc.fit_predict(X)
        fitted_models[lk] = hc
        m3 = _compute_three_metrics(X, labels)
        results.append({
            "linkage": lk,
            "n_clusters": n_clusters,
            "silhouette": m3["silhouette"],
            "davies_bouldin": m3["davies_bouldin"],
            "calinski_harabasz": m3["calinski_harabasz"],
        })

    results.sort(key=lambda r: (-r["silhouette"], r["davies_bouldin"]))
    best_linkage = results[0]["linkage"]
    return {
        "best_linkage": best_linkage,
        "best_model": fitted_models[best_linkage],
        "results": results,
    }


def tune_dbscan_params(
    X: np.ndarray,
    eps_values: Optional[List[float]] = None,
    min_samples_values: Optional[List[int]] = None,
    max_noise_ratio: float = 0.25,
) -> Dict[str, Any]:
    """Quét lưới (eps, min_samples) cho DBSCAN kèm đủ 3 độ đo nội tại (giới hạn nhiễu <= max_noise_ratio)."""
    if eps_values is None:
        eps_values = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    if min_samples_values is None:
        min_samples_values = [3, 4, 5, 6]

    best_score = -1.0
    best_params: Dict[str, Any] = {"eps": 0.35, "min_samples": 5}
    grid_results: List[Dict[str, Any]] = []
    max_noise = len(X) * max_noise_ratio

    for eps in eps_values:
        for ms in min_samples_values:
            db = DBSCANClustering(eps=eps, min_samples=ms)
            labels = db.fit_predict(X)
            m3 = _compute_three_metrics(X, labels)
            n_valid = int(np.sum(labels != -1))

            row = {
                "eps": eps,
                "min_samples": ms,
                "n_clusters": db.n_clusters_,
                "n_noise": db.n_noise_,
                "n_valid_samples": n_valid,
                "noise_pct": round(db.n_noise_ / len(X) * 100, 1),
                "silhouette": m3["silhouette"],
                "davies_bouldin": m3["davies_bouldin"],
                "calinski_harabasz": m3["calinski_harabasz"],
            }
            grid_results.append(row)

            if m3["silhouette"] > best_score and db.n_noise_ <= max_noise:
                best_score = m3["silhouette"]
                best_params = dict(row)

    valid_candidates = [r for r in grid_results if r["silhouette"] > 0 and r["n_noise"] <= max_noise]
    top_results = sorted(valid_candidates, key=lambda r: (-r["silhouette"], r["davies_bouldin"]))[:5]

    return {
        "best_params": best_params,
        "top_results": top_results,
        "grid_results": grid_results,
    }


def evaluate_feature_spaces(
    k: int = 5,
    n_init: int = 10,
    random_state: int = 42,
    precomputed_2d: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Khảo sát 3 không gian đặc trưng (2D, 3D, 4D) trên cả 3 thuật toán Scratch
    (K-Means, Hierarchical Ward, DBSCAN) với đủ 3 độ đo nội tại (Silhouette, DBI, CH).
    """
    space_results: Dict[str, Any] = {}
    feature_sets = [
        ("2d", "Không gian 2D (Income + Spending)", [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]),
        ("3d", "Không gian 3D (Age + Income + Spending)", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2]),
        ("4d", "Không gian 4D (Age + Gender + Income + Spend)", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2]),
    ]

    for f_code, label, eps_grid in feature_sets:
        X_s, _, f_names = prepare_clustering_features(feature_set=f_code)

        if f_code == "2d" and precomputed_2d is not None:
            km_m = precomputed_2d["kmeans"]
            hc_m = precomputed_2d["hierarchical"]
            db_m = precomputed_2d["dbscan"]
        else:
            km_lbls = KMeansClustering(n_clusters=k, n_init=n_init, random_state=random_state).fit_predict(X_s)
            km_m = {"n_clusters": k, **_compute_three_metrics(X_s, km_lbls)}

            hc_lbls = HierarchicalClustering(n_clusters=k, linkage="ward").fit_predict(X_s)
            hc_m = {"n_clusters": k, **_compute_three_metrics(X_s, hc_lbls)}

            db_best = tune_dbscan_params(X_s, eps_values=eps_grid)["best_params"]
            db_m = {
                "eps": db_best.get("eps", 0.35),
                "min_samples": db_best.get("min_samples", 5),
                "n_clusters": db_best.get("n_clusters", 0),
                "n_noise": db_best.get("n_noise", 0),
                "n_valid_samples": db_best.get("n_valid_samples", 0),
                "silhouette": db_best.get("silhouette", 0.0),
                "davies_bouldin": db_best.get("davies_bouldin", 0.0),
                "calinski_harabasz": db_best.get("calinski_harabasz", 0.0),
            }

        space_results[f_code] = {
            "label": label,
            "features": f_names,
            "n_features": len(f_names),
            "silhouette": km_m["silhouette"],
            "kmeans": km_m,
            "hierarchical": hc_m,
            "dbscan": db_m,
            "is_best": False,
        }

    # Tự động chọn không gian tốt nhất theo trung bình Silhouette của 2 mô hình phủ đủ 200 mẫu
    best_space = max(
        space_results,
        key=lambda c: (space_results[c]["kmeans"]["silhouette"] + space_results[c]["hierarchical"]["silhouette"]) / 2.0,
    )
    space_results[best_space]["is_best"] = True
    return space_results


def train_all_models(
    X: Optional[np.ndarray] = None,
    feature_set: str = "2d",
    scale_method: str = "standard",
    save_models: bool = True,
    n_init: int = 10,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Huấn luyện 3 mô hình gom cụm Scratch, thử nghiệm tham số đủ 3 độ đo và lưu vào models/saved_models/."""
    scaler_obj = None
    feature_names = ["Annual_Income_k$", "Spending_Score"]
    if X is None:
        X, scaler_obj, feature_names = prepare_clustering_features(
            feature_set=feature_set, scale_method=scale_method
        )

    # 1. Quét tìm K tối ưu cho K-Means (WCSS + đủ 3 độ đo Sil, DBI, CH)
    k_scan = scan_kmeans_k(X, n_init=n_init, random_state=random_state)
    elbow_dict = {row["k"]: row["wcss"] for row in k_scan}
    sil_kmeans_dict = {row["k"]: row["silhouette"] for row in k_scan}
    optimal_k = int(max(k_scan, key=lambda r: (r["silhouette"], -r["davies_bouldin"]))["k"])

    # 2. Huấn luyện K-Means Scratch
    km_scratch = KMeansClustering(n_clusters=optimal_k, n_init=n_init, random_state=random_state)
    km_labels = km_scratch.fit_predict(X)
    km_m3 = _compute_three_metrics(X, km_labels)

    # 3. Thử nghiệm 3 phép liên kết & chọn mô hình Hierarchical Scratch tốt nhất
    hc_tuning = tune_hierarchical_linkage(X, n_clusters=optimal_k)
    best_linkage = hc_tuning["best_linkage"]
    hc_scratch = hc_tuning["best_model"]
    hc_labels = hc_scratch.labels_
    hc_m3 = _compute_three_metrics(X, hc_labels)

    # 4. Quét lưới & huấn luyện DBSCAN Scratch
    db_tuning = tune_dbscan_params(X)
    best_eps = db_tuning["best_params"].get("eps", 0.35)
    best_ms = db_tuning["best_params"].get("min_samples", 5)

    db_scratch = DBSCANClustering(eps=best_eps, min_samples=best_ms)
    db_labels = db_scratch.fit_predict(X)
    db_valid_mask = db_labels != -1
    db_m3 = _compute_three_metrics(X, db_labels)

    # 5. Tổng hợp kết quả so sánh 3 mô hình trên 2D
    model_comparison = {
        "kmeans": {
            "name": "K-Means Clustering (Scratch)",
            "n_clusters": optimal_k,
            "n_valid_samples": int(len(X)),
            "silhouette_score": km_m3["silhouette"],
            "davies_bouldin_index": km_m3["davies_bouldin"],
            "calinski_harabasz_score": km_m3["calinski_harabasz"],
            "inertia": round(float(km_scratch.inertia_), 4),
            "hyperparameters": {"n_clusters": optimal_k, "init": "k-means++", "n_init": n_init},
            "labels": km_labels.tolist(),
        },
        "hierarchical": {
            "name": "Hierarchical Clustering (Scratch)",
            "n_clusters": optimal_k,
            "n_valid_samples": int(len(X)),
            "linkage": best_linkage,
            "silhouette_score": hc_m3["silhouette"],
            "davies_bouldin_index": hc_m3["davies_bouldin"],
            "calinski_harabasz_score": hc_m3["calinski_harabasz"],
            "hyperparameters": {"n_clusters": optimal_k, "linkage": best_linkage},
            "labels": hc_labels.tolist(),
        },
        "dbscan": {
            "name": "DBSCAN Clustering (Scratch)",
            "n_clusters": db_scratch.n_clusters_,
            "n_noise": db_scratch.n_noise_,
            "n_valid_samples": int(np.sum(db_valid_mask)),
            "eps": best_eps,
            "min_samples": best_ms,
            "silhouette_score": db_m3["silhouette"],
            "davies_bouldin_index": db_m3["davies_bouldin"],
            "calinski_harabasz_score": db_m3["calinski_harabasz"],
            "hyperparameters": {"eps": best_eps, "min_samples": best_ms},
            "labels": db_labels.tolist(),
        },
    }

    # Tự động chọn mô hình quán quân trong nhóm phân cụm đủ 100% mẫu
    if (km_m3["silhouette"], -km_m3["davies_bouldin"]) >= (hc_m3["silhouette"], -hc_m3["davies_bouldin"]):
        best_name = "kmeans"
        best_model_obj = km_scratch
    else:
        best_name = "hierarchical"
        best_model_obj = hc_scratch

    # 6. Khảo sát 2D / 3D / 4D trên cả 3 mô hình x 3 độ đo (tái dùng kết quả 2D đã khớp)
    precomputed_2d = None
    if feature_set == "2d":
        precomputed_2d = {
            "kmeans": {"n_clusters": optimal_k, **km_m3},
            "hierarchical": {"n_clusters": optimal_k, **hc_m3},
            "dbscan": {
                "eps": best_eps,
                "min_samples": best_ms,
                "n_clusters": db_scratch.n_clusters_,
                "n_noise": db_scratch.n_noise_,
                "n_valid_samples": int(np.sum(db_valid_mask)),
                **db_m3,
            },
        }
    feature_ablation = evaluate_feature_spaces(
        k=optimal_k, n_init=n_init, random_state=random_state, precomputed_2d=precomputed_2d
    )

    # 7. Lưu mô hình & metadata.json
    if save_models:
        SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model_obj, SAVED_MODELS_DIR / "best_model.joblib")
        joblib.dump(km_scratch, SAVED_MODELS_DIR / "kmeans_model.joblib")
        joblib.dump(db_scratch, SAVED_MODELS_DIR / "dbscan_model.joblib")
        joblib.dump(hc_scratch, SAVED_MODELS_DIR / "hierarchical_model.joblib")
        if scaler_obj is not None:
            joblib.dump(scaler_obj, SAVED_MODELS_DIR / "preprocessor.joblib")

        metadata = {
            "project_name": "Practice 3: Clustering Retail Customers",
            "optimal_k": optimal_k,
            "best_model": best_name,
            "features_used": feature_names,
            "feature_set": feature_set,
            "scaling_method": scale_method,
            "models_summary": {
                k: {m: v for m, v in info.items() if m != "labels"}
                for k, info in model_comparison.items()
            },
            "feature_ablation": feature_ablation,
            "kmeans_k_search": k_scan,
            "hierarchical_linkage_search": hc_tuning["results"],
            "dbscan_tuning_top": db_tuning["top_results"],
            "elbow_wcss": {str(k): v for k, v in elbow_dict.items()},
            "silhouette_by_k": {str(k): v for k, v in sil_kmeans_dict.items()},
        }
        with open(SAVED_MODELS_DIR / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

    return {
        "kmeans": km_scratch,
        "dbscan": db_scratch,
        "hierarchical": hc_scratch,
        "optimal_k": optimal_k,
        "best_model_name": best_name,
        "comparison": model_comparison,
        "feature_ablation": feature_ablation,
        "kmeans_k_search": k_scan,
        "hierarchical_linkage_search": hc_tuning["results"],
        "dbscan_tuning_top": db_tuning["top_results"],
        "elbow": elbow_dict,
        "silhouette_by_k": sil_kmeans_dict,
    }
