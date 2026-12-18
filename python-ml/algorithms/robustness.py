"""Módulo 7: Análisis de perturbación y robustez sobre copia del conjunto de prueba."""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import accuracy_score, f1_score

from preprocessing.pipeline import extract_structured_features


SCENARIO_LABELS = {
    "missing_values": "Valores ausentes (30%)",
    "unknown_categories": "Categorías desconocidas (30%)",
    "degraded_info": "Información degradada (30%)",
}


def _degrade_value(val: Any, rng: np.random.Generator) -> Any:
    """Degrada un valor de texto o código simulando errores de digitación o truncamiento."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return val
    text = str(val)
    if len(text) <= 2:
        return "XX"
    mode = int(rng.integers(0, 3))
    if mode == 0:
        # Truncamiento parcial
        cut = max(2, len(text) // 2)
        return text[:cut]
    if mode == 1:
        # Ruido de caracteres
        return text[:-2] + "#?"
    # Alteración de prefijo/sufijo
    return "ERR_" + text[2:]


def apply_perturbation(
    X_test_raw: pd.DataFrame,
    target_feature: str,
    scenario: str,
    rate: float = 0.30,
    random_state: int = 42,
) -> pd.DataFrame:
    """Aplica perturbación controlada a una COPIA del conjunto de prueba sin alterar el original."""
    if target_feature not in X_test_raw.columns:
        raise ValueError(
            f"La variable '{target_feature}' no existe en el conjunto de prueba. "
            f"Disponibles: {list(X_test_raw.columns)}"
        )

    perturbed = X_test_raw.copy(deep=True)
    n_rows = len(perturbed)
    n_affected = max(1, int(round(n_rows * rate)))
    rng = np.random.default_rng(random_state)
    indices = rng.choice(perturbed.index.to_numpy(), size=min(n_affected, n_rows), replace=False)

    if scenario == "missing_values":
        perturbed.loc[indices, target_feature] = np.nan
    elif scenario == "unknown_categories":
        for i, idx in enumerate(indices):
            perturbed.loc[idx, target_feature] = f"CATEGORIA_DESCONOCIDA_{i % 7}"
    elif scenario == "degraded_info":
        for idx in indices:
            perturbed.loc[idx, target_feature] = _degrade_value(perturbed.loc[idx, target_feature], rng)
    else:
        raise ValueError(f"Escenario de perturbación no soportado: {scenario}")

    return perturbed


def evaluate_robustness(
    models: Dict[str, Any],
    preprocessor: Any,
    X_test_raw: pd.DataFrame,
    y_test: Any,
    original_metrics: List[Dict[str, Any]],
    target_feature: str = "EMPRESA_PRESTADORA",
    scenario: str = "all",
    rate: float = 0.30,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Evalúa uno o los tres escenarios de perturbación sin reentrenar ni filtrar información."""
    scenarios = (
        ["missing_values", "unknown_categories", "degraded_info"]
        if scenario == "all"
        else [scenario]
    )

    orig_by_algo = {m["algorithm"]: m for m in original_metrics}
    y_test_str = [str(v) for v in y_test]

    scenario_reports: List[Dict[str, Any]] = []
    stability_accumulator: Dict[str, List[float]] = {name: [] for name in models}

    for sc in scenarios:
        t0 = time.perf_counter()
        X_pert_raw = apply_perturbation(
            X_test_raw=X_test_raw,
            target_feature=target_feature,
            scenario=sc,
            rate=rate,
            random_state=random_state,
        )
        X_pert_feat = extract_structured_features(X_pert_raw)
        X_pert_sparse = preprocessor.transform(X_pert_feat)
        if not sparse.issparse(X_pert_sparse):
            X_pert_sparse = sparse.csr_matrix(X_pert_sparse)
        else:
            X_pert_sparse = X_pert_sparse.tocsr()

        algo_results: List[Dict[str, Any]] = []
        for algo_name, model in models.items():
            orig = orig_by_algo[algo_name]
            y_pred_pert = [str(v) for v in model.predict(X_pert_sparse)]
            acc_pert = float(accuracy_score(y_test_str, y_pred_pert))
            f1_macro_pert = float(f1_score(y_test_str, y_pred_pert, average="macro", zero_division=0))
            f1_weighted_pert = float(f1_score(y_test_str, y_pred_pert, average="weighted", zero_division=0))

            acc_orig = float(orig["accuracy"])
            f1_orig = float(orig["f1_macro"])

            acc_var_pct = round(((acc_pert - acc_orig) / acc_orig) * 100.0, 2) if acc_orig > 0 else 0.0
            f1_var_pct = round(((f1_macro_pert - f1_orig) / f1_orig) * 100.0, 2) if f1_orig > 0 else 0.0

            stability_accumulator[algo_name].append(abs(f1_var_pct))

            algo_results.append(
                {
                    "algorithm": algo_name,
                    "accuracy_original": round(acc_orig, 4),
                    "accuracy_perturbed": round(acc_pert, 4),
                    "accuracy_variation_pct": acc_var_pct,
                    "f1_original": round(f1_orig, 4),
                    "f1_perturbed": round(f1_macro_pert, 4),
                    "f1_weighted_perturbed": round(f1_weighted_pert, 4),
                    "f1_variation_pct": f1_var_pct,
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        most_stable_sc = min(algo_results, key=lambda r: abs(r["f1_variation_pct"]))["algorithm"]

        scenario_reports.append(
            {
                "scenario": sc,
                "scenario_label": SCENARIO_LABELS.get(sc, sc),
                "target_feature": target_feature,
                "perturbation_rate": rate,
                "affected_rows": max(1, int(round(len(X_test_raw) * rate))),
                "total_test_rows": int(len(X_test_raw)),
                "processing_time_ms": elapsed_ms,
                "most_stable_algorithm": most_stable_sc,
                "results": algo_results,
            }
        )

    avg_degradation = {
        algo: round(float(np.mean(vals)), 2) if vals else 0.0
        for algo, vals in stability_accumulator.items()
    }
    overall_most_stable = min(avg_degradation.items(), key=lambda kv: kv[1])[0]

    return {
        "target_feature": target_feature,
        "perturbation_rate": rate,
        "overall_most_stable_algorithm": overall_most_stable,
        "average_abs_f1_variation_pct": avg_degradation,
        "scenarios": scenario_reports,
        "methodology_note": (
            "Perturbación ejecutada exclusivamente sobre una copia del conjunto de prueba, "
            "aplicando el preprocesador previamente ajustado en entrenamiento (cero fuga de datos)."
        ),
    }
