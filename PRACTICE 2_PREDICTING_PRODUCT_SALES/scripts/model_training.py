"""
Module huấn luyện 3 mô hình hồi quy Scratch, kiểm định chéo 5-Fold CV (đủ 5 độ đo trên đơn vị INR)
và tinh chỉnh siêu tham số qua GridSearchCV.
"""
from pathlib import Path
import sys
import time
from typing import Dict, Any, Optional, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, make_scorer
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import Pipeline

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models.algorithms import (
    LinearRegressionScratch,
    DecisionTreeRegressorScratch,
    RandomForestRegressorScratch
)

# Mẫu con đại diện dùng cho bước dò siêu tham số GridSearchCV (sau đó luôn fit lại trên 100% Train)
DEFAULT_GRID_SUBSAMPLE = 10000


def _inr_r2_score(y_true_log, y_pred_log) -> float:
    """Chuyển ngược expm1 về tiền thật INR rồi tính R2 để đồng bộ thang đo với tập Test."""
    y_true_inr = np.clip(np.expm1(np.asarray(y_true_log, dtype=np.float64)), 0.0, None)
    y_pred_inr = np.clip(np.expm1(np.clip(y_pred_log, -10.0, 15.0)), 0.0, None)
    return float(r2_score(y_true_inr, y_pred_inr))


def create_scratch_models() -> Dict[str, Any]:
    """Khởi tạo 3 mô hình hồi quy tự viết bằng NumPy với bộ tham số mặc định chuẩn."""
    return {
        "Linear Regression": LinearRegressionScratch(
            l2=1e-4,              # Phạt L2 nhẹ để ma trận ổn định
            fit_intercept=True    # Luôn học hệ số chặn để giữ ý nghĩa trọng số đặc trưng
        ),
        "Decision Tree Regressor": DecisionTreeRegressorScratch(
            max_depth=6,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        ),
        "Random Forest Regressor": RandomForestRegressorScratch(
            n_estimators=20,
            max_depth=8,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=42
        )
    }


def build_training_pipelines(
    preprocessor: Any,
    models: Optional[Dict[str, Any]] = None
) -> Dict[str, Pipeline]:
    """Ghép ColumnTransformer và mô hình hồi quy thành Pipeline khép kín chống rò rỉ trong CV."""
    if models is None:
        models = create_scratch_models()

    pipelines = {}
    for name, model in models.items():
        pipelines[name] = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", model)
        ])
    return pipelines


def _log_progress(logger: Optional[Any], message: str) -> None:
    """Ghi tiến độ huấn luyện ra logger (nếu chạy script) hoặc stdout (nếu chạy notebook)."""
    if logger is not None:
        logger.info(message)
    else:
        print(message)


def evaluate_cv_models(
    pipelines: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: int = 5,
    sample_size: Optional[int] = None,
    random_state: int = 42,
    logger: Optional[Any] = None
) -> pd.DataFrame:
    """
    Đánh giá kiểm định chéo K-Fold CV với đầy đủ 5 độ đo (R2, RMSE, MAE, MSE, MAPE)
    đã đổi ngược expm1 về đơn vị tiền thật INR (đồng bộ hoàn toàn với bảng Test).
    """
    if sample_size is not None and len(X_train) > sample_size:
        X_eval = X_train.sample(n=sample_size, random_state=random_state)
        y_eval = y_train.loc[X_eval.index]
    else:
        X_eval = X_train
        y_eval = y_train

    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    records = []
    total_models = len(pipelines)

    for idx, (name, pipe) in enumerate(pipelines.items(), 1):
        t_model = time.time()
        if total_models > 1:
            _log_progress(logger, f"  [{idx}/{total_models}] Đang chạy {cv}-Fold CV mặc định cho {name} ({len(X_eval):,} mẫu)...")

        r2_list, rmse_list, mae_list, mse_list, mape_list = [], [], [], [], []

        for tr_idx, va_idx in kf.split(X_eval):
            fold_pipe = clone(pipe)
            fold_pipe.fit(X_eval.iloc[tr_idx], y_eval.iloc[tr_idx])

            y_pred_log = fold_pipe.predict(X_eval.iloc[va_idx])
            y_pred_inr = np.clip(np.expm1(np.clip(y_pred_log, -10.0, 15.0)), 0.0, None)
            y_true_inr = np.clip(np.expm1(y_eval.iloc[va_idx].to_numpy(dtype=np.float64)), 0.0, None)

            mse_val = mean_squared_error(y_true_inr, y_pred_inr)
            r2_list.append(r2_score(y_true_inr, y_pred_inr))
            mse_list.append(mse_val)
            rmse_list.append(np.sqrt(mse_val))
            mae_list.append(mean_absolute_error(y_true_inr, y_pred_inr))

            non_zero = y_true_inr != 0
            mape_val = (
                float(np.mean(np.abs((y_true_inr[non_zero] - y_pred_inr[non_zero]) / y_true_inr[non_zero])) * 100.0)
                if np.any(non_zero)
                else 0.0
            )
            mape_list.append(mape_val)

        row = {
            "Mô hình": name,
            "CV R2": round(float(np.mean(r2_list)), 4),
            "CV RMSE (INR)": round(float(np.mean(rmse_list)), 2),
            "CV MAE (INR)": round(float(np.mean(mae_list)), 2),
            "CV MSE": round(float(np.mean(mse_list)), 2),
            "CV MAPE (%)": round(float(np.mean(mape_list)), 2)
        }
        records.append(row)
        if total_models > 1:
            _log_progress(
                logger,
                f"  ✔ [{idx}/{total_models}] {name} xong ({time.time() - t_model:.2f}s) | "
                f"CV R2={row['CV R2']:.4f}, RMSE={row['CV RMSE (INR)']:.2f} INR, "
                f"MAE={row['CV MAE (INR)']:.2f} INR, MAPE={row['CV MAPE (%)']:.2f}%"
            )

    return pd.DataFrame(records)


def get_default_param_grids() -> Dict[str, Dict[str, Any]]:
    """Lưới siêu tham số đem dò qua GridSearchCV cho 3 mô hình hồi quy Scratch."""
    return {
        "Linear Regression": {
            "regressor__l2": [0.001, 0.01, 0.1, 1.0]
        },
        "Decision Tree Regressor": {
            "regressor__max_depth": [6, 8, 10],
            "regressor__min_samples_split": [5, 10],
            "regressor__min_samples_leaf": [3, 5]
        },
        "Random Forest Regressor": {
            "regressor__n_estimators": [15, 25],
            "regressor__max_depth": [8, 12],
            "regressor__max_features": [0.5, 0.7],
            "regressor__min_samples_split": [5, 10],
            "regressor__min_samples_leaf": [3, 5]
        }
    }


def tune_grid_search(
    pipelines: Dict[str, Pipeline],
    param_grids: Optional[Dict[str, Dict[str, Any]]] = None,
    X_train: Optional[pd.DataFrame] = None,
    y_train: Optional[pd.Series] = None,
    cv: int = 3,
    subsample_size: Optional[int] = DEFAULT_GRID_SUBSAMPLE,
    random_state: int = 42,
    models_dir: Optional[Union[str, Path]] = None,
    return_summary: bool = False,
    eval_cv: int = 5,
    eval_sample_size: Optional[int] = None,
    logger: Optional[Any] = None
):
    """Dò siêu tham số tối ưu qua GridSearchCV (thang INR), chấm lại K-Fold CV đủ 5 độ đo và huấn luyện trên 100% Train."""
    if param_grids is None:
        param_grids = get_default_param_grids()

    save_dir = Path(models_dir) if models_dir else BASE_DIR / "models" / "saved_models"
    save_dir.mkdir(parents=True, exist_ok=True)

    if subsample_size is not None and len(X_train) > subsample_size:
        X_sub = X_train.sample(n=subsample_size, random_state=random_state)
        y_sub = y_train.loc[X_sub.index]
    else:
        X_sub = X_train
        y_sub = y_train

    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    inr_scorer = make_scorer(_inr_r2_score)
    tuned_models: Dict[str, Pipeline] = {}
    summary_records = []

    file_map = {
        "Linear Regression": "linear_regression.joblib",
        "Decision Tree Regressor": "decision_tree.joblib",
        "Random Forest Regressor": "random_forest.joblib"
    }

    total_models = len(pipelines)
    for idx, (name, pipe) in enumerate(pipelines.items(), 1):
        grid = param_grids.get(name, {})
        n_combos = 1 if grid else 0
        for vals in grid.values():
            n_combos *= len(vals)

        t_gs = time.time()
        if grid:
            _log_progress(
                logger,
                f"  [{idx}/{total_models}] {name}: Bắt đầu GridSearchCV "
                f"({n_combos} tổ hợp x {cv}-Fold = {n_combos * cv} lượt trên {len(X_sub):,} mẫu)..."
            )
            gs = GridSearchCV(pipe, param_grid=grid, cv=kf, scoring=inr_scorer, n_jobs=1, verbose=2)
            gs.fit(X_sub, y_sub)
            best_p = gs.best_params_
            pipe.set_params(**best_p)
        else:
            best_p = {}
        clean_params = {k.replace("regressor__", ""): v for k, v in best_p.items()}
        _log_progress(logger, f"    • GridSearchCV xong ({time.time() - t_gs:.2f}s) | Tham số tối ưu: {clean_params}")

        # Chấm lại K-Fold CV đủ 5 độ đo INR sau khi nạp bộ siêu tham số tối ưu (cùng mặt bằng so với Mục 1)
        t_cv = time.time()
        post_cv_row = evaluate_cv_models(
            {name: pipe},
            X_train=X_train,
            y_train=y_train,
            cv=eval_cv,
            sample_size=eval_sample_size,
            random_state=random_state,
            logger=None
        ).iloc[0]
        _log_progress(
            logger,
            f"    • {eval_cv}-Fold CV sau tối ưu ({time.time() - t_cv:.2f}s): "
            f"R2={post_cv_row['CV R2']:.4f}, RMSE={post_cv_row['CV RMSE (INR)']:.2f} INR, "
            f"MAE={post_cv_row['CV MAE (INR)']:.2f} INR, MAPE={post_cv_row['CV MAPE (%)']:.2f}%"
        )

        # Huấn luyện chính thức trên toàn bộ 100% tập Train với bộ siêu tham số tốt nhất
        t_fit = time.time()
        pipe.fit(X_train, y_train)
        tuned_models[name] = pipe
        if name in file_map:
            joblib.dump(pipe, save_dir / file_map[name])

        summary_records.append({
            "Mô hình": name,
            "Best CV R2": float(post_cv_row["CV R2"]),
            "Best CV RMSE (INR)": float(post_cv_row["CV RMSE (INR)"]),
            "Best CV MAE (INR)": float(post_cv_row["CV MAE (INR)"]),
            "Best CV MSE": float(post_cv_row["CV MSE"]),
            "Best CV MAPE (%)": float(post_cv_row["CV MAPE (%)"]),
            "Siêu tham số tối ưu": clean_params
        })
        _log_progress(
            logger,
            f"  ✔ [{idx}/{total_models}] {name}: Huấn luyện 100% Train ({len(X_train):,} mẫu) & lưu xong ({time.time() - t_fit:.2f}s)."
        )

    summary_df = pd.DataFrame(summary_records)
    if return_summary:
        return tuned_models, summary_df
    return tuned_models
