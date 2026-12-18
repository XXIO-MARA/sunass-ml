"""Entrenamiento, validación cruzada y comparación justa de los 3 algoritmos:
- SVM Lineal (LinearSVC)
- K-Nearest Neighbors (KNeighborsClassifier sobre matriz dispersa)
- Árbol de Decisión (DecisionTreeClassifier)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Convierte márgenes de decisión a puntajes de confianza normalizados [0, 1]."""
    arr = np.atleast_2d(logits)
    if arr.shape[1] == 1:
        # Caso binario: decision_function devuelve 1 columna
        p1 = 1.0 / (1.0 + np.exp(-np.clip(arr[:, 0], -30, 30)))
        return np.column_stack([1.0 - p1, p1])
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp_scores = np.exp(np.clip(shifted, -30, 30))
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


def predict_with_confidence(model: Any, X_sparse: Any) -> Dict[str, Any]:
    """Genera predicciones y confianza estimada para un modelo entrenado."""
    preds = model.predict(X_sparse)
    classes = [str(c) for c in model.classes_]
    confidences: List[float] = []
    probs_list: List[Dict[str, float]] = []

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_sparse)
        for row in proba:
            confidences.append(round(float(np.max(row)), 4))
            probs_list.append({cls: round(float(p), 4) for cls, p in zip(classes, row)})
    elif hasattr(model, "decision_function"):
        df_vals = model.decision_function(X_sparse)
        proba = _softmax(df_vals)
        for row in proba:
            confidences.append(round(float(np.max(row)), 4))
            probs_list.append({cls: round(float(p), 4) for cls, p in zip(classes, row)})
    else:
        for pred in preds:
            confidences.append(1.0)
            probs_list.append({cls: (1.0 if cls == str(pred) else 0.0) for cls in classes})

    return {
        "predictions": [str(p) for p in preds],
        "confidences": confidences,
        "probabilities": probs_list,
    }


def _evaluate_model(
    name: str,
    model: Any,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    train_time_ms: float,
    cv_folds: int,
    best_params: Dict[str, Any],
    explainability_rating: str,
    explainability_note: str,
) -> Dict[str, Any]:
    """Calcula métricas reales sobre el conjunto de prueba y validación cruzada."""
    t_inf0 = time.perf_counter()
    y_pred = model.predict(X_test)
    inference_time_ms = round((time.perf_counter() - t_inf0) * 1000.0, 2)

    labels = sorted([str(c) for c in np.unique(np.concatenate([np.asarray(y_train), np.asarray(y_test)]))])
    y_test_str = [str(v) for v in y_test]
    y_pred_str = [str(v) for v in y_pred]

    acc = float(accuracy_score(y_test_str, y_pred_str))
    prec_macro = float(precision_score(y_test_str, y_pred_str, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test_str, y_pred_str, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test_str, y_pred_str, average="macro", zero_division=0))

    prec_weighted = float(precision_score(y_test_str, y_pred_str, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_test_str, y_pred_str, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_test_str, y_pred_str, average="weighted", zero_division=0))

    cm = confusion_matrix(y_test_str, y_pred_str, labels=labels).tolist()
    report = classification_report(y_test_str, y_pred_str, labels=labels, output_dict=True, zero_division=0)

    cv_acc_mean = None
    cv_f1_mean = None
    if cv_folds >= 2:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        cv_res = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring={"acc": "accuracy", "f1_macro": "f1_macro"},
            n_jobs=1,
        )
        cv_acc_mean = round(float(np.mean(cv_res["test_acc"])), 4)
        cv_f1_mean = round(float(np.mean(cv_res["test_f1_macro"])), 4)

    return {
        "algorithm": name,
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "cv_folds": cv_folds,
        "cv_accuracy_mean": cv_acc_mean,
        "cv_f1_macro_mean": cv_f1_mean,
        "train_time_ms": round(train_time_ms, 2),
        "inference_time_ms": inference_time_ms,
        "best_params": {str(k): str(v) for k, v in best_params.items()},
        "explainability": explainability_rating,
        "explainability_note": explainability_note,
        "class_labels": labels,
        "confusion_matrix": cm,
        "classification_report": report,
    }


def train_all_algorithms(
    X_train_sparse: Any,
    y_train: Any,
    X_test_sparse: Any,
    y_test: Any,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Entrena SVM Lineal, KNN y Árbol de Decisión de forma independiente y justa."""
    y_train_arr = np.asarray(y_train, dtype=str)
    y_test_arr = np.asarray(y_test, dtype=str)

    unique_classes, counts = np.unique(y_train_arr, return_counts=True)
    min_class_count = int(np.min(counts)) if len(counts) > 0 else 0
    cv_folds = min(5, min_class_count) if min_class_count >= 2 and len(unique_classes) >= 2 else 0
    inner_cv = StratifiedKFold(n_splits=max(2, min(3, min_class_count)), shuffle=True, random_state=random_state) if min_class_count >= 2 else None

    models: Dict[str, Any] = {}
    metrics_list: List[Dict[str, Any]] = []

    # ---------------------------------------------------------
    # A. SVM Lineal
    # ---------------------------------------------------------
    t0 = time.perf_counter()
    if inner_cv is not None:
        svm_grid = GridSearchCV(
            LinearSVC(random_state=random_state, max_iter=5000, dual="auto"),
            param_grid={"C": [0.25, 1.0, 2.5]},
            cv=inner_cv,
            scoring="f1_macro",
            n_jobs=1,
        )
        svm_grid.fit(X_train_sparse, y_train_arr)
        svm_model = svm_grid.best_estimator_
        svm_params = svm_grid.best_params_
    else:
        svm_model = LinearSVC(C=1.0, random_state=random_state, max_iter=5000, dual="auto")
        svm_model.fit(X_train_sparse, y_train_arr)
        svm_params = {"C": 1.0}
    svm_train_ms = (time.perf_counter() - t0) * 1000.0
    models["SVM Lineal"] = svm_model
    metrics_list.append(
        _evaluate_model(
            name="SVM Lineal",
            model=svm_model,
            X_train=X_train_sparse,
            y_train=y_train_arr,
            X_test=X_test_sparse,
            y_test=y_test_arr,
            train_time_ms=svm_train_ms,
            cv_folds=cv_folds,
            best_params=svm_params,
            explainability_rating="Media-Alta",
            explainability_note="Coeficientes lineales por clase sobre variables codificadas.",
        )
    )

    # ---------------------------------------------------------
    # B. K-Nearest Neighbors (KNN)
    # ---------------------------------------------------------
    t0 = time.perf_counter()
    max_k = max(1, min(15, X_train_sparse.shape[0] - 1))
    candidate_ks = [k for k in (3, 5, 7, 11, 15) if k <= max_k] or [1]
    if inner_cv is not None and X_train_sparse.shape[0] >= 10:
        knn_grid = GridSearchCV(
            KNeighborsClassifier(algorithm="brute"),
            param_grid={
                "n_neighbors": candidate_ks,
                "weights": ["uniform", "distance"],
                "metric": ["cosine", "euclidean"],
            },
            cv=inner_cv,
            scoring="f1_macro",
            n_jobs=1,
        )
        knn_grid.fit(X_train_sparse, y_train_arr)
        knn_model = knn_grid.best_estimator_
        knn_params = knn_grid.best_params_
    else:
        k_val = min(5, max_k)
        knn_model = KNeighborsClassifier(n_neighbors=k_val, algorithm="brute", metric="cosine")
        knn_model.fit(X_train_sparse, y_train_arr)
        knn_params = {"n_neighbors": k_val, "weights": "uniform", "metric": "cosine"}
    knn_train_ms = (time.perf_counter() - t0) * 1000.0
    models["KNN"] = knn_model
    metrics_list.append(
        _evaluate_model(
            name="KNN",
            model=knn_model,
            X_train=X_train_sparse,
            y_train=y_train_arr,
            X_test=X_test_sparse,
            y_test=y_test_arr,
            train_time_ms=knn_train_ms,
            cv_folds=cv_folds,
            best_params=knn_params,
            explainability_rating="Media (Basada en casos)",
            explainability_note="Explicación mediante los k expedientes históricos más cercanos.",
        )
    )

    # ---------------------------------------------------------
    # C. Árbol de Decisión
    # ---------------------------------------------------------
    t0 = time.perf_counter()
    if inner_cv is not None:
        dt_grid = GridSearchCV(
            DecisionTreeClassifier(random_state=random_state),
            param_grid={
                "max_depth": [4, 6, 8, 12, None],
                "min_samples_leaf": [1, 5, 10],
                "criterion": ["gini", "entropy"],
            },
            cv=inner_cv,
            scoring="f1_macro",
            n_jobs=1,
        )
        dt_grid.fit(X_train_sparse, y_train_arr)
        dt_model = dt_grid.best_estimator_
        dt_params = dt_grid.best_params_
    else:
        dt_model = DecisionTreeClassifier(max_depth=6, random_state=random_state)
        dt_model.fit(X_train_sparse, y_train_arr)
        dt_params = {"max_depth": 6, "min_samples_leaf": 1, "criterion": "gini"}
    dt_train_ms = (time.perf_counter() - t0) * 1000.0
    models["Árbol de Decisión"] = dt_model
    metrics_list.append(
        _evaluate_model(
            name="Árbol de Decisión",
            model=dt_model,
            X_train=X_train_sparse,
            y_train=y_train_arr,
            X_test=X_test_sparse,
            y_test=y_test_arr,
            train_time_ms=dt_train_ms,
            cv_folds=cv_folds,
            best_params=dt_params,
            explainability_rating="Alta",
            explainability_note="Reglas explícitas si-entonces, importancia de variables y árbol trazable.",
        )
    )

    # Selección automática del mejor modelo según rendimiento balanceado y velocidad en producción
    ranked = sorted(
        metrics_list,
        key=lambda m: (m["f1_macro"], m["accuracy"], m["f1_weighted"], -m["inference_time_ms"]),
        reverse=True,
    )
    winner = ranked[0]
    winner_name = winner["algorithm"]
    winner_reason = (
        f"Seleccionado '{winner_name}' por lograr el mayor F1-Macro ({winner['f1_macro']:.4f}) "
        f"y Accuracy ({winner['accuracy']:.4f}) en el conjunto de prueba, con tiempo de inferencia "
        f"de {winner['inference_time_ms']:.2f} ms."
    )

    return {
        "models": models,
        "metrics": metrics_list,
        "winning_algorithm": winner_name,
        "winning_reason": winner_reason,
    }
