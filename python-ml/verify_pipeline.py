"""Script de verificación funcional de extremo a extremo del motor ML sobre el dataset oficial SUNASS."""

import json
import sys
from pathlib import Path

import config  # noqa: F401
from algorithms.explainability import explain_models, explain_single_prediction
from algorithms.robustness import evaluate_robustness
from algorithms.trainer import predict_with_confidence, train_all_algorithms
from preprocessing.pipeline import audit_dataset, extract_structured_features, load_dataframe_from_bytes, preprocess_and_split


def main() -> None:
    csv_path = Path(__file__).resolve().parent.parent / "data" / "sunass_resoluciones_oficial.csv"
    if not csv_path.exists():
        print(f"ERROR: No se encontró el dataset en {csv_path}")
        sys.exit(1)

    content = csv_path.read_bytes()
    df, ftype = load_dataframe_from_bytes(content, csv_path.name)
    audit = audit_dataset(df, filename=csv_path.name, file_type=ftype)
    print("=== AUDITORÍA DATASET OFICIAL ===")
    print(f"Filas: {audit['row_count']} | Columnas: {audit['col_count']} | Nulos: {audit['total_nulls']} | Duplicados exactos: {audit['exact_duplicates']}")
    print(f"Objetivo: {audit['target_column']} -> {audit['category_distribution']}")
    print(f"Inconsistencias de espacios: {audit['whitespace_inconsistencies']}")

    prep = preprocess_and_split(df, min_freq=5, top_k=50, test_size=0.20, random_state=42)
    print("\n=== PREPROCESAMIENTO DISPERSO ===")
    print(json.dumps(prep["summary"], indent=2, ensure_ascii=False))

    train_res = train_all_algorithms(
        X_train_sparse=prep["X_train_sparse"],
        y_train=prep["y_train"],
        X_test_sparse=prep["X_test_sparse"],
        y_test=prep["y_test"],
        random_state=42,
    )
    print("\n=== COMPARACIÓN DE LOS 3 ALGORITMOS ===")
    for m in train_res["metrics"]:
        print(
            f"- {m['algorithm']}: Accuracy={m['accuracy']:.4f}, F1-Macro={m['f1_macro']:.4f}, "
            f"F1-Weighted={m['f1_weighted']:.4f}, CV-Acc={m['cv_accuracy_mean']}, "
            f"Train={m['train_time_ms']}ms, Inf={m['inference_time_ms']}ms, Params={m['best_params']}"
        )
    print(f"GANADOR: {train_res['winning_algorithm']} -> {train_res['winning_reason']}")

    rob = evaluate_robustness(
        models=train_res["models"],
        preprocessor=prep["preprocessor"],
        X_test_raw=prep["X_test_raw"],
        y_test=prep["y_test"],
        original_metrics=train_res["metrics"],
        target_feature="EMPRESA_PRESTADORA",
        scenario="all",
        rate=0.30,
    )
    print("\n=== ANÁLISIS DE ROBUSTEZ (30% PERTURBACIÓN EN EMPRESA_PRESTADORA) ===")
    print(f"Algoritmo más estable globalmente: {rob['overall_most_stable_algorithm']}")
    print("Degradación promedio |F1%|:", rob["average_abs_f1_variation_pct"])
    for sc in rob["scenarios"]:
        print(f"Escenario {sc['scenario_label']}: más estable = {sc['most_stable_algorithm']} ({sc['processing_time_ms']}ms)")
        for r in sc["results"]:
            print(f"   {r['algorithm']}: Acc {r['accuracy_original']} -> {r['accuracy_perturbed']} ({r['accuracy_variation_pct']}%), F1 {r['f1_original']} -> {r['f1_perturbed']} ({r['f1_variation_pct']}%)")

    exp = explain_models(
        models=train_res["models"],
        feature_names=prep["feature_names"],
        X_train_raw=prep["X_train_raw"],
        y_train=prep["y_train"],
        X_test_sparse=prep["X_test_sparse"],
    )
    print("\n=== EXPLICABILIDAD ===")
    print(f"Árbol de decisión: profundidad={exp['decision_tree']['depth']}, hojas={exp['decision_tree']['n_leaves']}")
    print("Top 5 importancias Árbol:", exp["decision_tree"]["top_importances"][:5])
    print("Top 5 pesos SVM:", exp["svm_linear"]["global_importance"][:5])
    print("KNN vecinos de muestra:", len(exp["knn"]["sample_test_neighbors"]))

    # Prueba de predicción individual
    sample_df = prep["X_test_raw"].iloc[[0]]
    X_s = prep["preprocessor"].transform(extract_structured_features(sample_df))
    winner = train_res["winning_algorithm"]
    pred = predict_with_confidence(train_res["models"][winner], X_s)
    local_e = explain_single_prediction(
        winner, train_res["models"][winner], X_s, prep["feature_names"],
        prep["X_train_raw"], prep["y_train"], pred["predictions"][0]
    )
    print("\n=== PRUEBA DE INFERENCIA INDIVIDUAL ===")
    print(f"Entrada: {sample_df.to_dict(orient='records')[0]}")
    print(f"Predicción ({winner}): {pred['predictions'][0]} | Confianza: {pred['confidences'][0]}")
    print(f"Explicación local: {local_e}")


if __name__ == "__main__":
    main()
