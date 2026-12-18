"""Microservicio REST FastAPI para Machine Learning - SUNASS-ML."""

from __future__ import annotations

import config  # noqa: F401 - debe ir primero para añadir .packages a sys.path si existe

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from scipy import sparse

from algorithms.explainability import explain_models, explain_single_prediction
from algorithms.robustness import evaluate_robustness
from algorithms.trainer import predict_with_confidence, train_all_algorithms
from preprocessing.pipeline import (
    audit_dataset,
    extract_structured_features,
    load_dataframe_from_bytes,
    preprocess_and_split,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sunass-ml-service")

app = FastAPI(
    title="SUNASS-ML Microservice",
    description="Servicio de preprocesamiento, entrenamiento ML, robustez y explicabilidad para reclamos SUNASS.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ACTIVE_DATASET_META = config.DATA_STORAGE_DIR / "active_dataset.json"
ACTIVE_DATASET_PARQUET_OR_CSV = config.DATA_STORAGE_DIR / "active_dataset.csv"
ACTIVE_BUNDLE_PATH = config.MODEL_STORAGE_DIR / "latest_bundle.joblib"
ACTIVE_SUMMARY_PATH = config.MODEL_STORAGE_DIR / "latest_summary.json"
_ACTIVE_BUNDLE_CACHE: Dict[str, Any] = {"mtime_ns": None, "bundle": None}


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Error no controlado en microservicio Python ML")
    return JSONResponse(
        status_code=500,
        content={"detail": f"Error interno en el servicio Python ML: {exc}"},
    )


def _verify_api_key(x_api_key: Optional[str]) -> None:
    if config.APP_API_KEY and x_api_key != config.APP_API_KEY:
        raise HTTPException(status_code=401, detail="API Key inválida o ausente.")


class TrainRequest(BaseModel):
    target_column: Optional[str] = None
    min_freq: int = Field(default=config.RARE_CATEGORY_MIN_FREQ, ge=1, le=100)
    top_k: int = Field(default=config.HIGH_CARDINALITY_TOP_K, ge=5, le=500)
    test_size: float = Field(default=config.TEST_SIZE, ge=0.10, le=0.40)
    drop_duplicates: bool = True


class PredictRequest(BaseModel):
    expediente: str = Field(..., min_length=1, max_length=60)
    empresa_prestadora: str = Field(..., min_length=1, max_length=150)
    fecha_referencia: Optional[str] = Field(default="20231031", max_length=20)
    algorithm: Optional[str] = None
    extra_fields: Dict[str, str] = Field(default_factory=dict)


class RobustnessRequest(BaseModel):
    target_feature: str = Field(default="EMPRESA_PRESTADORA")
    scenario: str = Field(default="all")  # missing_values | unknown_categories | degraded_info | all
    perturbation_rate: float = Field(default=0.30, ge=0.05, le=0.80)


def _routing_suggestion(predicted_category: str, confidence: float, expediente: str) -> str:
    """Genera sugerencia de direccionamiento no vinculante para revisión humana."""
    cat_upper = predicted_category.upper()
    if "UNIPERSONAL 1" in cat_upper:
        detail = (
            "Sugerencia de direccionamiento hacia Sala Unipersonal 1 del TRASS "
            "(asociada históricamente a expedientes de consumo medido <= 150 m3 con terminación impar)."
        )
    elif "UNIPERSONAL 2" in cat_upper:
        detail = (
            "Sugerencia de direccionamiento hacia Sala Unipersonal 2 del TRASS "
            "(asociada históricamente a expedientes de consumo medido <= 150 m3 con terminación par)."
        )
    elif "COLEGIADA" in cat_upper:
        detail = (
            "Sugerencia de direccionamiento hacia Sala Colegiada del TRASS "
            "(asociada históricamente a tipologías distintas al consumo medido o casos de mayor complejidad)."
        )
    else:
        detail = f"Sugerencia de categorización experimental hacia '{predicted_category}'."

    return (
        f"{detail} Expediente evaluado: {expediente}. Confianza estadística estimada: {confidence * 100:.1f}%. "
        "AVISO: Esta salida es una recomendación experimental de apoyo y NO constituye una decisión "
        "administrativa oficial; requiere verificación de materia y volumen reclamado por un especialista."
    )


def _load_active_dataset() -> pd.DataFrame:
    if not ACTIVE_DATASET_PARQUET_OR_CSV.exists():
        raise HTTPException(
            status_code=400,
            detail="No hay ningún dataset cargado actualmente. Suba primero un archivo CSV o XLSX.",
        )
    return pd.read_csv(ACTIVE_DATASET_PARQUET_OR_CSV, dtype=str)


def _extract_model_summary(bundle: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "trained_at": bundle.get("trained_at"),
        "winning_algorithm": bundle.get("winning_algorithm"),
        "winning_reason": bundle.get("winning_reason"),
        "preprocessing_summary": bundle.get("preprocessing_summary"),
        "metrics": bundle.get("metrics"),
        "available_algorithms": list(bundle.get("models", {}).keys()),
        "raw_predictor_cols": bundle.get("raw_predictor_cols", []),
        "known_empresas": bundle.get("known_empresas", []),
    }


def _load_active_bundle() -> Dict[str, Any]:
    if not ACTIVE_BUNDLE_PATH.exists():
        _ACTIVE_BUNDLE_CACHE["mtime_ns"] = None
        _ACTIVE_BUNDLE_CACHE["bundle"] = None
        raise HTTPException(
            status_code=400,
            detail="No hay modelos entrenados todavía. Ejecute primero el entrenamiento.",
        )
    mtime_ns = ACTIVE_BUNDLE_PATH.stat().st_mtime_ns
    if _ACTIVE_BUNDLE_CACHE["bundle"] is not None and _ACTIVE_BUNDLE_CACHE["mtime_ns"] == mtime_ns:
        return _ACTIVE_BUNDLE_CACHE["bundle"]
    bundle = joblib.load(ACTIVE_BUNDLE_PATH)
    _ACTIVE_BUNDLE_CACHE["mtime_ns"] = mtime_ns
    _ACTIVE_BUNDLE_CACHE["bundle"] = bundle
    return bundle


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "UP",
        "service": "SUNASS-ML Python Engine",
        "dataset_loaded": ACTIVE_DATASET_PARQUET_OR_CSV.exists(),
        "models_trained": ACTIVE_BUNDLE_PATH.exists(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/ml/status")
def status() -> Dict[str, Any]:
    dataset_meta: Dict[str, Any] = {}
    if ACTIVE_DATASET_META.exists():
        dataset_meta = json.loads(ACTIVE_DATASET_META.read_text(encoding="utf-8"))

    model_summary: Dict[str, Any] = {}
    if ACTIVE_SUMMARY_PATH.exists():
        model_summary = json.loads(ACTIVE_SUMMARY_PATH.read_text(encoding="utf-8"))
    elif ACTIVE_BUNDLE_PATH.exists():
        bundle = _load_active_bundle()
        model_summary = _extract_model_summary(bundle)
        ACTIVE_SUMMARY_PATH.write_text(
            json.dumps(model_summary, ensure_ascii=False), encoding="utf-8"
        )

    return {
        "status": "UP",
        "dataset_loaded": ACTIVE_DATASET_PARQUET_OR_CSV.exists(),
        "models_trained": ACTIVE_BUNDLE_PATH.exists(),
        "dataset_audit": dataset_meta,
        "training_result": model_summary,
    }


@app.post("/api/ml/dataset/audit")
async def upload_and_audit_dataset(
    file: UploadFile = File(...),
    target_column: Optional[str] = Form(default=None),
    x_api_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    filename = file.filename or "dataset.csv"
    lower = filename.lower()
    if not (lower.endswith(".csv") or lower.endswith(".xlsx") or lower.endswith(".xls")):
        raise HTTPException(status_code=400, detail="Solo se permiten archivos .csv o .xlsx.")

    content = await file.read()
    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="El archivo subido está vacío.")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"El archivo excede el límite máximo permitido de {config.MAX_UPLOAD_MB} MB.",
        )

    try:
        df, file_type = load_dataframe_from_bytes(content, filename)
        audit = audit_dataset(df, filename=filename, file_type=file_type, target_col=target_column)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error procesando archivo %s", filename)
        raise HTTPException(status_code=500, detail=f"Error al analizar el dataset: {exc}") from exc

    # Persistir dataset activo como CSV normalizado para las siguientes etapas
    df.to_csv(ACTIVE_DATASET_PARQUET_OR_CSV, index=False, encoding="utf-8")
    ACTIVE_DATASET_META.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    return audit


@app.post("/api/ml/train")
def train_models(
    req: TrainRequest,
    x_api_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    df = _load_active_dataset()

    try:
        prep = preprocess_and_split(
            df=df,
            target_col=req.target_column,
            min_freq=req.min_freq,
            top_k=req.top_k,
            test_size=req.test_size,
            random_state=config.RANDOM_STATE,
            drop_duplicates=req.drop_duplicates,
        )

        train_res = train_all_algorithms(
            X_train_sparse=prep["X_train_sparse"],
            y_train=prep["y_train"],
            X_test_sparse=prep["X_test_sparse"],
            y_test=prep["y_test"],
            random_state=config.RANDOM_STATE,
        )

        explainability = explain_models(
            models=train_res["models"],
            feature_names=prep["feature_names"],
            X_train_raw=prep["X_train_raw"],
            y_train=prep["y_train"],
            X_test_sparse=prep["X_test_sparse"],
        )

        known_empresas: List[str] = []
        if "EMPRESA_PRESTADORA" in prep["X_train_raw"].columns:
            known_empresas = sorted(
                prep["X_train_raw"]["EMPRESA_PRESTADORA"].dropna().astype(str).unique().tolist()
            )

        trained_at = datetime.now(timezone.utc).isoformat()
        bundle = {
            "trained_at": trained_at,
            "target_col": prep["target_col"],
            "raw_predictor_cols": prep["raw_predictor_cols"],
            "feature_names": prep["feature_names"],
            "preprocessor": prep["preprocessor"],
            "models": train_res["models"],
            "metrics": train_res["metrics"],
            "winning_algorithm": train_res["winning_algorithm"],
            "winning_reason": train_res["winning_reason"],
            "preprocessing_summary": prep["summary"],
            "explainability": explainability,
            "X_train_raw": prep["X_train_raw"],
            "y_train": prep["y_train"],
            "X_test_raw": prep["X_test_raw"],
            "y_test": prep["y_test"],
            "known_empresas": known_empresas,
        }
        joblib.dump(bundle, ACTIVE_BUNDLE_PATH, compress=3)
        _ACTIVE_BUNDLE_CACHE["mtime_ns"] = ACTIVE_BUNDLE_PATH.stat().st_mtime_ns
        _ACTIVE_BUNDLE_CACHE["bundle"] = bundle
        ACTIVE_SUMMARY_PATH.write_text(
            json.dumps(_extract_model_summary(bundle), ensure_ascii=False),
            encoding="utf-8",
        )

        return {
            "trained_at": trained_at,
            "model_artifact_path": str(ACTIVE_BUNDLE_PATH.name),
            "target_column": prep["target_col"],
            "preprocessing_summary": prep["summary"],
            "metrics": train_res["metrics"],
            "winning_algorithm": train_res["winning_algorithm"],
            "winning_reason": train_res["winning_reason"],
            "explainability": explainability,
            "known_empresas": known_empresas,
            "raw_predictor_cols": prep["raw_predictor_cols"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error durante el entrenamiento ML")
        raise HTTPException(status_code=500, detail=f"Error en entrenamiento ML: {exc}") from exc


@app.post("/api/ml/predict")
def predict_claim(
    req: PredictRequest,
    x_api_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    bundle = _load_active_bundle()

    models: Dict[str, Any] = bundle["models"]
    chosen_algo = req.algorithm or bundle["winning_algorithm"]
    if chosen_algo not in models:
        raise HTTPException(
            status_code=400,
            detail=f"Algoritmo '{chosen_algo}' no disponible. Opciones: {list(models.keys())}",
        )

    # Construir fila con las columnas crudas esperadas por el preprocesador
    row_dict: Dict[str, Any] = {}
    for col in bundle["raw_predictor_cols"]:
        upper = col.upper()
        if upper == "EXPEDIENTE":
            row_dict[col] = req.expediente.strip()
        elif upper == "EMPRESA_PRESTADORA":
            row_dict[col] = req.empresa_prestadora.strip()
        elif upper in ("FECHA_RESOLUCION", "FECHA_REFERENCIA", "FECHA"):
            clean_date = "".join(ch for ch in (req.fecha_referencia or "") if ch.isdigit())
            row_dict[col] = clean_date if len(clean_date) == 8 else "20231031"
        else:
            row_dict[col] = req.extra_fields.get(col, req.extra_fields.get(upper, "DESCONOCIDO"))

    try:
        df_single = pd.DataFrame([row_dict])
        X_feat = extract_structured_features(df_single)
        X_sparse = bundle["preprocessor"].transform(X_feat)
        if not sparse.issparse(X_sparse):
            X_sparse = sparse.csr_matrix(X_sparse)
        else:
            X_sparse = X_sparse.tocsr()

        model = models[chosen_algo]
        pred_out = predict_with_confidence(model, X_sparse)
        predicted_cat = pred_out["predictions"][0]
        confidence = pred_out["confidences"][0]
        probabilities = pred_out["probabilities"][0]

        local_exp = explain_single_prediction(
            algorithm_name=chosen_algo,
            model=model,
            X_single_sparse=X_sparse,
            feature_names=bundle["feature_names"],
            X_train_raw=bundle["X_train_raw"],
            y_train=bundle["y_train"],
            predicted_class=predicted_cat,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error durante la clasificación individual de reclamo")
        raise HTTPException(status_code=500, detail=f"Error al clasificar reclamo: {exc}") from exc

    return {
        "expediente": req.expediente.strip(),
        "empresa_prestadora": req.empresa_prestadora.strip(),
        "fecha_referencia": row_dict.get("FECHA_RESOLUCION", req.fecha_referencia),
        "algorithm_used": chosen_algo,
        "is_winning_model": chosen_algo == bundle["winning_algorithm"],
        "predicted_category": predicted_cat,
        "confidence": confidence,
        "class_probabilities": probabilities,
        "routing_suggestion": _routing_suggestion(predicted_cat, confidence, req.expediente.strip()),
        "local_explanation": local_exp,
        "disclaimer": (
            "Resultado generado como apoyo experimental para revisión humana; "
            "no constituye resolución administrativa oficial de SUNASS."
        ),
    }


@app.post("/api/ml/robustness")
def run_robustness(
    req: RobustnessRequest,
    x_api_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    bundle = _load_active_bundle()

    try:
        report = evaluate_robustness(
            models=bundle["models"],
            preprocessor=bundle["preprocessor"],
            X_test_raw=bundle["X_test_raw"],
            y_test=bundle["y_test"],
            original_metrics=bundle["metrics"],
            target_feature=req.target_feature.upper(),
            scenario=req.scenario,
            rate=req.perturbation_rate,
            random_state=config.RANDOM_STATE,
        )
        return report
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error en análisis de robustez")
        raise HTTPException(status_code=500, detail=f"Error en análisis de robustez: {exc}") from exc


@app.get("/api/ml/explainability")
def get_explainability(x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _verify_api_key(x_api_key)
    bundle = _load_active_bundle()
    return bundle["explainability"]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=config.ML_HOST, port=config.ML_PORT, reload=False)
