"""Módulo 8: Análisis de explicabilidad para Árbol de Decisión, SVM Lineal y KNN."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.tree import _tree, export_text


def _clean_feature_name(raw_name: str) -> str:
    return raw_name.replace("cat__", "").replace("num__", "")


def _tree_to_json(tree_model: Any, feature_names: List[str], max_depth_view: int = 4) -> Dict[str, Any]:
    """Convierte el árbol de decisión a una estructura jerárquica JSON para visualización."""
    tree_ = tree_model.tree_
    classes = [str(c) for c in tree_model.classes_]
    cleaned_names = [_clean_feature_name(f) for f in feature_names]

    def recurse(node_id: int, depth: int) -> Dict[str, Any]:
        samples = int(tree_.n_node_samples[node_id])
        value = tree_.value[node_id][0]
        pred_idx = int(np.argmax(value))
        pred_class = classes[pred_idx]
        counts = {cls: int(round(v)) for cls, v in zip(classes, value)}

        is_leaf = tree_.feature[node_id] == _tree.TREE_UNDEFINED
        if is_leaf or depth >= max_depth_view:
            return {
                "node_id": int(node_id),
                "is_leaf": True,
                "truncated": not is_leaf and depth >= max_depth_view,
                "predicted_class": pred_class,
                "samples": samples,
                "class_counts": counts,
            }

        feat_idx = int(tree_.feature[node_id])
        feat_name = cleaned_names[feat_idx] if feat_idx < len(cleaned_names) else f"feat_{feat_idx}"
        threshold = round(float(tree_.threshold[node_id]), 4)
        return {
            "node_id": int(node_id),
            "is_leaf": False,
            "feature": feat_name,
            "threshold": threshold,
            "predicted_class": pred_class,
            "samples": samples,
            "class_counts": counts,
            "left": recurse(int(tree_.children_left[node_id]), depth + 1),
            "right": recurse(int(tree_.children_right[node_id]), depth + 1),
        }

    return recurse(0, 0)


def explain_models(
    models: Dict[str, Any],
    feature_names: List[str],
    X_train_raw: Any,
    y_train: Any,
    X_test_sparse: Any = None,
) -> Dict[str, Any]:
    """Genera explicabilidad global e inspeccionable para los tres modelos."""
    cleaned_names = [_clean_feature_name(f) for f in feature_names]

    # 1. Árbol de Decisión
    dt = models["Árbol de Decisión"]
    importances = dt.feature_importances_
    top_dt_idx = np.argsort(importances)[::-1][:15]
    dt_importances = [
        {"feature": cleaned_names[i], "importance": round(float(importances[i]), 4)}
        for i in top_dt_idx
        if importances[i] > 0
    ]
    rules_text = export_text(dt, feature_names=cleaned_names, max_depth=4)
    tree_structure = _tree_to_json(dt, feature_names, max_depth_view=4)

    # 2. SVM Lineal
    svm = models["SVM Lineal"]
    svm_classes = [str(c) for c in svm.classes_]
    coef = np.atleast_2d(svm.coef_)
    if coef.shape[0] == 1 and len(svm_classes) == 2:
        coef = np.vstack([-coef[0], coef[0]])

    mean_abs_coef = np.mean(np.abs(coef), axis=0)
    top_svm_idx = np.argsort(mean_abs_coef)[::-1][:15]
    svm_global = [
        {"feature": cleaned_names[i], "mean_abs_weight": round(float(mean_abs_coef[i]), 4)}
        for i in top_svm_idx
        if mean_abs_coef[i] > 0
    ]

    svm_per_class: Dict[str, List[Dict[str, Any]]] = {}
    for cls_idx, cls_name in enumerate(svm_classes):
        row_coef = coef[cls_idx]
        pos_idx = np.argsort(row_coef)[::-1][:8]
        svm_per_class[cls_name] = [
            {"feature": cleaned_names[i], "weight": round(float(row_coef[i]), 4)}
            for i in pos_idx
        ]

    # 3. KNN: vecinos más cercanos de un caso representativo de prueba (si disponible)
    knn = models["KNN"]
    knn_sample_neighbors: List[Dict[str, Any]] = []
    if X_test_sparse is not None and X_test_sparse.shape[0] > 0:
        sample_vec = X_test_sparse[0]
        k = min(int(getattr(knn, "n_neighbors", 5)), len(X_train_raw))
        distances, indices = knn.kneighbors(sample_vec, n_neighbors=k)
        for dist, idx in zip(distances[0], indices[0]):
            raw_row = X_train_raw.iloc[int(idx)].to_dict()
            knn_sample_neighbors.append(
                {
                    "train_index": int(idx),
                    "distance": round(float(dist), 4),
                    "actual_category": str(y_train.iloc[int(idx)]),
                    "expediente": str(raw_row.get("EXPEDIENTE", "")),
                    "empresa_prestadora": str(raw_row.get("EMPRESA_PRESTADORA", "")),
                }
            )

    return {
        "disclaimer": (
            "Los pesos, importancias y vecinos representan asociaciones estadísticas aprendidas "
            "del historial de resoluciones y NO constituyen una explicación causal ni jurídica."
        ),
        "decision_tree": {
            "depth": int(dt.get_depth()),
            "n_leaves": int(dt.get_n_leaves()),
            "top_importances": dt_importances,
            "rules_text": rules_text,
            "tree_structure": tree_structure,
        },
        "svm_linear": {
            "global_importance": svm_global,
            "per_class_top_weights": svm_per_class,
        },
        "knn": {
            "n_neighbors": int(getattr(knn, "n_neighbors", 5)),
            "metric": str(getattr(knn, "metric", "cosine")),
            "weights": str(getattr(knn, "weights", "uniform")),
            "sample_test_neighbors": knn_sample_neighbors,
        },
    }


def explain_single_prediction(
    algorithm_name: str,
    model: Any,
    X_single_sparse: Any,
    feature_names: List[str],
    X_train_raw: Any,
    y_train: Any,
    predicted_class: str,
) -> Dict[str, Any]:
    """Genera explicación local de apoyo para una predicción individual de reclamo."""
    cleaned_names = [_clean_feature_name(f) for f in feature_names]
    vec = X_single_sparse.toarray()[0] if X_single_sparse.shape[1] <= 500 else None

    if algorithm_name == "KNN":
        k = min(int(getattr(model, "n_neighbors", 5)), len(X_train_raw))
        distances, indices = model.kneighbors(X_single_sparse, n_neighbors=k)
        neighbors = []
        for dist, idx in zip(distances[0], indices[0]):
            raw_row = X_train_raw.iloc[int(idx)].to_dict()
            neighbors.append(
                {
                    "distance": round(float(dist), 4),
                    "category": str(y_train.iloc[int(idx)]),
                    "expediente": str(raw_row.get("EXPEDIENTE", "")),
                    "empresa_prestadora": str(raw_row.get("EMPRESA_PRESTADORA", "")),
                }
            )
        return {"type": "knn_neighbors", "neighbors": neighbors}

    if algorithm_name == "SVM Lineal" and vec is not None:
        classes = [str(c) for c in model.classes_]
        cls_idx = classes.index(predicted_class) if predicted_class in classes else 0
        coef = np.atleast_2d(model.coef_)
        if coef.shape[0] == 1 and len(classes) == 2:
            coef = np.vstack([-coef[0], coef[0]])
        contributions = vec * coef[cls_idx]
        active = np.where(vec != 0)[0]
        sorted_active = sorted(active, key=lambda i: abs(contributions[i]), reverse=True)[:8]
        return {
            "type": "svm_contributions",
            "top_contributions": [
                {
                    "feature": cleaned_names[i],
                    "contribution": round(float(contributions[i]), 4),
                }
                for i in sorted_active
            ],
        }

    # Árbol de Decisión: camino de decisión
    if algorithm_name == "Árbol de Decisión":
        node_indicator = model.decision_path(X_single_sparse)
        node_index = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]
        tree_ = model.tree_
        path_steps = []
        for nid in node_index:
            feat_id = int(tree_.feature[nid])
            if feat_id == _tree.TREE_UNDEFINED:
                continue
            fname = cleaned_names[feat_id] if feat_id < len(cleaned_names) else f"feat_{feat_id}"
            thresh = round(float(tree_.threshold[nid]), 4)
            val = float(X_single_sparse[0, feat_id])
            op = "<=" if val <= thresh else ">"
            path_steps.append(f"{fname} ({round(val, 3)} {op} {thresh})")
        return {"type": "decision_path", "steps": path_steps}

    return {"type": "summary", "note": "Explicación no disponible para este vector."}
