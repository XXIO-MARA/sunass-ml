"""Módulo de análisis, limpieza y preprocesamiento de datos para SUNASS-ML.

Características clave:
- Ingesta segura de archivos CSV y XLSX sin rutas locales fijas.
- Auditoría de calidad de datos (nulos, duplicados, inconsistencias de espacios,
  categorías poco frecuentes y alta cardinalidad).
- Prevención estricta de fuga de información (data leakage):
  * Excluye NUMERO_RESOLUCION porque contiene textualmente la sala resolutiva
    y se asigna al emitir la resolución (post-resolución).
  * Realiza el split estratificado entrenamiento/prueba ANTES de ajustar
    agrupadores de categorías raras, imputadores, OneHotEncoder y escaladores.
- Conservación de matrices dispersas (scipy.sparse.csr_matrix) en todo el flujo.
"""

from __future__ import annotations

import io
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder

LEAKAGE_COLUMN_TOKENS = ("NUMERO_RESOLUCION", "NRO_RESOLUCION", "RESOLUCION")
TARGET_CANDIDATES = ("SALA", "MATERIA", "RESULTADO", "AREA_RESOLUTIVA", "CATEGORIA")
EXPECTED_DOMAIN_COLUMNS = ("EMPRESA_PRESTADORA", "LOCALIDAD", "MATERIA")


def normalize_text(value: Any) -> Any:
    """Normaliza espacios múltiples y bordes sin alterar valores nulos."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "n/a"}:
        return np.nan
    return re.sub(r"\s+", " ", text)


def load_dataframe_from_bytes(content: bytes, filename: str) -> Tuple[pd.DataFrame, str]:
    """Carga un CSV o XLSX en memoria validando extensión y estructura."""
    lower = filename.lower()
    if lower.endswith(".csv"):
        last_err: Optional[Exception] = None
        for encoding in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
            try:
                text = content.decode(encoding)
                sample = text[:4096]
                sep = ";" if sample.count(";") > sample.count(",") else ","
                df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str)
                df.columns = [re.sub(r"\s+", "_", str(c).strip().upper()) for c in df.columns]
                return df, "CSV"
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        raise ValueError(f"No se pudo leer el archivo CSV: {last_err}")

    if lower.endswith(".xlsx") or lower.endswith(".xls"):
        df = pd.read_excel(io.BytesIO(content), dtype=str)
        df.columns = [re.sub(r"\s+", "_", str(c).strip().upper()) for c in df.columns]
        return df, "XLSX"

    raise ValueError("Formato no soportado. Solo se admiten archivos CSV o XLSX.")


def extract_structured_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extrae variables derivadas deterministas a nivel de fila (sin data leakage).

    En el dataset oficial de SUNASS:
    - EXPEDIENTE contiene año, correlativo numérico, último dígito (paridad impar/par
      documentada en el TRASS para consumo medido <= 150 m3) y posible sufijo alfabético.
    - FECHA_RESOLUCION (o FECHA_REFERENCIA en inferencia) aporta mes y día de la semana.
    """
    out = pd.DataFrame(index=df.index)

    # 1. Variables categóricas reales presentes
    for col in df.columns:
        upper = col.upper()
        if upper in LEAKAGE_COLUMN_TOKENS:
            continue
        if upper in ("SALA", "EXPEDIENTE", "FECHA_RESOLUCION", "FECHA_REFERENCIA"):
            continue
        out[upper] = df[col].map(normalize_text)

    # 2. Descomposición estructurada de EXPEDIENTE
    if "EXPEDIENTE" in df.columns:
        exp_series = df["EXPEDIENTE"].map(normalize_text).fillna("DESCONOCIDO").astype(str)
        years: List[float] = []
        nums: List[float] = []
        last_digits: List[float] = []
        parities: List[str] = []
        has_alpha_suffix: List[float] = []
        num_lengths: List[float] = []

        for val in exp_series:
            # Ejemplo: 2023-37490 o 2022-35863A
            year_match = re.match(r"^(\d{4})[-/]", val)
            years.append(float(year_match.group(1)) if year_match else np.nan)

            after_sep = val.split("-", 1)[1] if "-" in val else val
            digits_only = re.findall(r"\d", after_sep)
            if digits_only:
                correlative_str = "".join(digits_only)
                nums.append(float(correlative_str))
                last_d = int(digits_only[-1])
                last_digits.append(float(last_d))
                parities.append("IMPAR" if last_d % 2 == 1 else "PAR")
                num_lengths.append(float(len(correlative_str)))
            else:
                nums.append(np.nan)
                last_digits.append(np.nan)
                parities.append("DESCONOCIDO")
                num_lengths.append(np.nan)

            has_alpha_suffix.append(1.0 if re.search(r"[A-Za-z]$", after_sep) else 0.0)

        out["EXP_ANIO_REL"] = [y - 2020.0 if not np.isnan(y) else np.nan for y in years]
        out["EXP_CORRELATIVO"] = nums
        out["EXP_ULTIMO_DIGITO"] = last_digits
        out["EXP_PARIDAD"] = parities
        out["EXP_SUFIJO_ALFA"] = has_alpha_suffix
        out["EXP_LONGITUD_NUM"] = num_lengths

    # 3. Variables temporales reales (FECHA_RESOLUCION en histórico o FECHA_REFERENCIA en reclamo)
    date_col = None
    for candidate in ("FECHA_RESOLUCION", "FECHA_REFERENCIA", "FECHA"):
        if candidate in df.columns:
            date_col = candidate
            break

    if date_col is not None:
        raw_dates = df[date_col].map(normalize_text).fillna("").astype(str)
        clean_digits = raw_dates.str.replace(r"[^0-9]", "", regex=True)
        parsed = pd.to_datetime(clean_digits, format="%Y%m%d", errors="coerce")
        out["FECHA_MES"] = parsed.dt.month.astype(float)
        out["FECHA_DIA"] = parsed.dt.day.astype(float)
        out["FECHA_DIA_SEMANA"] = parsed.dt.dayofweek.astype(float)

    return out


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Agrupa categorías poco frecuentes y excedentes de alta cardinalidad en 'OTROS'.

    Se ajusta EXCLUSIVAMENTE con el conjunto de entrenamiento para evitar data leakage.
    """

    def __init__(self, min_freq: int = 5, top_k: int = 50, other_label: str = "OTROS_POCO_FRECUENTES"):
        self.min_freq = min_freq
        self.top_k = top_k
        self.other_label = other_label
        self.frequent_categories_: Dict[int, set] = {}
        self.stats_: List[Dict[str, Any]] = []

    def fit(self, X: Any, y: Any = None) -> "RareCategoryGrouper":
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        self.frequent_categories_ = {}
        self.stats_ = []
        n_cols = arr.shape[1]
        for idx in range(n_cols):
            col_vals = pd.Series(arr[:, idx]).fillna("DESCONOCIDO").astype(str)
            counts = col_vals.value_counts()
            valid = counts[counts >= self.min_freq].head(self.top_k)
            kept = set(valid.index.tolist())
            self.frequent_categories_[idx] = kept
            self.stats_.append(
                {
                    "col_index": idx,
                    "original_unique": int(counts.shape[0]),
                    "kept_unique": int(len(kept)),
                    "grouped_rare_count": int(max(0, counts.shape[0] - len(kept))),
                }
            )
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        out = arr.copy()
        for idx in range(arr.shape[1]):
            kept = self.frequent_categories_.get(idx, set())
            col_series = pd.Series(arr[:, idx]).fillna("DESCONOCIDO").astype(str)
            out[:, idx] = col_series.where(col_series.isin(kept), other=self.other_label).to_numpy()
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is None:
            return np.asarray([f"col_{i}" for i in range(len(self.frequent_categories_))], dtype=object)
        return np.asarray(input_features, dtype=object)


def detect_target_column(df: pd.DataFrame, preferred: Optional[str] = None) -> str:
    """Identifica la variable objetivo disponible en el diccionario real."""
    if preferred and preferred.upper() in df.columns:
        return preferred.upper()
    for candidate in TARGET_CANDIDATES:
        if candidate in df.columns:
            return candidate
    for col in df.columns:
        if col.upper() not in LEAKAGE_COLUMN_TOKENS and col.upper() != "EXPEDIENTE":
            return col
    raise ValueError("No se encontró una columna objetivo válida para clasificación.")


def audit_dataset(df: pd.DataFrame, filename: str, file_type: str, target_col: Optional[str] = None) -> Dict[str, Any]:
    """Genera auditoría completa del dataset oficial (Módulo 2) sin inventar datos."""
    resolved_target = detect_target_column(df, target_col)

    cleaned_df = df.copy()
    for col in cleaned_df.columns:
        cleaned_df[col] = cleaned_df[col].map(normalize_text)

    nulls_per_col = {col: int(cleaned_df[col].isna().sum()) for col in cleaned_df.columns}
    total_nulls = int(sum(nulls_per_col.values()))
    exact_duplicates = int(cleaned_df.duplicated().sum())
    exp_duplicates = int(cleaned_df["EXPEDIENTE"].duplicated().sum()) if "EXPEDIENTE" in cleaned_df.columns else 0

    whitespace_inconsistencies: Dict[str, int] = {}
    for col in df.columns:
        raw_vals = df[col].dropna().astype(str)
        norm_vals = raw_vals.map(lambda s: re.sub(r"\s+", " ", s.strip()))
        diff_count = int((raw_vals != norm_vals).sum())
        if diff_count > 0:
            whitespace_inconsistencies[col] = diff_count

    columns_info = []
    for col in cleaned_df.columns:
        non_null = cleaned_df[col].dropna()
        is_numeric = bool(pd.to_numeric(non_null, errors="coerce").notna().all()) if len(non_null) > 0 else False
        unique_count = int(non_null.nunique())
        top_vals = non_null.value_counts().head(5).to_dict()
        columns_info.append(
            {
                "name": col,
                "inferred_type": "Numérico" if is_numeric else "Texto / Categórico",
                "non_null_count": int(len(non_null)),
                "null_count": nulls_per_col[col],
                "unique_count": unique_count,
                "high_cardinality": unique_count > 20,
                "top_values": {str(k): int(v) for k, v in top_vals.items()},
            }
        )

    target_series = cleaned_df[resolved_target].dropna()
    category_distribution = {str(k): int(v) for k, v in target_series.value_counts().items()}

    # Análisis específico de alta cardinalidad (EMPRESA_PRESTADORA y, si existieran, LOCALIDAD / MATERIA)
    high_cardinality_audit: Dict[str, Any] = {}
    for domain_col in EXPECTED_DOMAIN_COLUMNS:
        if domain_col in cleaned_df.columns:
            vc = cleaned_df[domain_col].dropna().value_counts()
            rare = vc[vc <= 5]
            high_cardinality_audit[domain_col] = {
                "present": True,
                "unique_categories": int(vc.shape[0]),
                "top_10": {str(k): int(v) for k, v in vc.head(10).items()},
                "rare_categories_le_5": {str(k): int(v) for k, v in rare.items()},
                "rare_count": int(rare.shape[0]),
            }
        else:
            high_cardinality_audit[domain_col] = {
                "present": False,
                "note": (
                    f"La columna '{domain_col}' no existe en el diccionario oficial de resoluciones "
                    "de segunda instancia SUNASS (solo incluye EXPEDIENTE, EMPRESA_PRESTADORA, "
                    "NUMERO_RESOLUCION, SALA y FECHA_RESOLUCION)."
                ),
            }

    # Estadísticas descriptivas adicionales
    date_stats: Dict[str, Any] = {}
    if "FECHA_RESOLUCION" in cleaned_df.columns:
        valid_dates = cleaned_df["FECHA_RESOLUCION"].dropna().astype(str)
        if len(valid_dates) > 0:
            date_stats = {
                "min_date": str(valid_dates.min()),
                "max_date": str(valid_dates.max()),
                "unique_dates": int(valid_dates.nunique()),
            }

    preview_rows = cleaned_df.head(100).fillna("").to_dict(orient="records")

    return {
        "filename": filename,
        "file_type": file_type,
        "row_count": int(cleaned_df.shape[0]),
        "col_count": int(cleaned_df.shape[1]),
        "total_nulls": total_nulls,
        "nulls_per_column": nulls_per_col,
        "exact_duplicates": exact_duplicates,
        "expediente_duplicates": exp_duplicates,
        "whitespace_inconsistencies": whitespace_inconsistencies,
        "target_column": resolved_target,
        "target_categories": len(category_distribution),
        "category_distribution": category_distribution,
        "columns_info": columns_info,
        "high_cardinality_audit": high_cardinality_audit,
        "date_stats": date_stats,
        "leakage_warnings": [
            "NUMERO_RESOLUCION se excluye del modelado predictivo porque contiene el nombre "
            "de la SALA emisora y corresponde a un dato posterior al ingreso del reclamo."
        ]
        if any(c in cleaned_df.columns for c in LEAKAGE_COLUMN_TOKENS)
        else [],
        "domain_note": (
            "Clasificación experimental sobre datos oficiales del TRASS-SUNASS. "
            "La etiqueta SALA representa la sala resolutiva asignada; al no existir en el dataset "
            "las columnas materia, localidad ni volumen reclamado (m3), el modelo estima una "
            "sugerencia estadística de apoyo para revisión humana, no una decisión administrativa oficial."
        ),
        "preview_rows": preview_rows,
    }


def preprocess_and_split(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    min_freq: int = 5,
    top_k: int = 50,
    test_size: float = 0.20,
    random_state: int = 42,
    drop_duplicates: bool = True,
) -> Dict[str, Any]:
    """Ejecuta limpieza, división estratificada y transformación dispersa sin fuga de datos."""
    t0 = time.perf_counter()
    resolved_target = detect_target_column(df, target_col)

    cleaned = df.copy()
    for col in cleaned.columns:
        cleaned[col] = cleaned[col].map(normalize_text)

    rows_before = int(cleaned.shape[0])
    cols_before = int(cleaned.shape[1])

    # Eliminar filas sin variable objetivo
    cleaned = cleaned.dropna(subset=[resolved_target]).copy()
    dropped_null_target = rows_before - int(cleaned.shape[0])

    # Eliminación de duplicados exactos cuando corresponda
    duplicates_removed = 0
    if drop_duplicates:
        before_dedup = int(cleaned.shape[0])
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before_dedup - int(cleaned.shape[0])

    y = cleaned[resolved_target].astype(str)
    # Separar predictores excluyendo explícitamente objetivo y columnas con leakage
    raw_predictor_cols = [
        c for c in cleaned.columns if c != resolved_target and c.upper() not in LEAKAGE_COLUMN_TOKENS
    ]
    X_raw = cleaned[raw_predictor_cols].copy()

    # División entrenamiento / prueba ANTES de ajustar cualquier transformador
    class_counts = y.value_counts()
    can_stratify = bool((class_counts >= 2).all() and len(class_counts) >= 2)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if can_stratify else None,
    )

    # Extraer variables estructuradas por fila (determinista, sin fuga)
    X_train_feat = extract_structured_features(X_train_raw)
    X_test_feat = extract_structured_features(X_test_raw)

    numeric_cols = [c for c in X_train_feat.columns if pd.api.types.is_numeric_dtype(X_train_feat[c])]
    categorical_cols = [c for c in X_train_feat.columns if c not in numeric_cols]

    # Preprocesador conservando matrices dispersas (CSR)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="DESCONOCIDO")),
            ("rare_grouper", RareCategoryGrouper(min_freq=min_freq, top_k=top_k)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MaxAbsScaler()),
        ]
    )

    transformers = []
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        sparse_threshold=1.0,  # Garantiza salida scipy.sparse CSR sin densificar
    )

    X_train_sparse = preprocessor.fit_transform(X_train_feat, y_train)
    X_test_sparse = preprocessor.transform(X_test_feat)

    if not sparse.issparse(X_train_sparse):
        X_train_sparse = sparse.csr_matrix(X_train_sparse)
    else:
        X_train_sparse = X_train_sparse.tocsr()

    if not sparse.issparse(X_test_sparse):
        X_test_sparse = sparse.csr_matrix(X_test_sparse)
    else:
        X_test_sparse = X_test_sparse.tocsr()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    feature_names: List[str] = []
    try:
        feature_names = [str(n) for n in preprocessor.get_feature_names_out()]
    except Exception:  # noqa: BLE001
        feature_names = [f"feat_{i}" for i in range(X_train_sparse.shape[1])]

    # Estadísticas reales de dispersión y memoria
    total_cells_train = X_train_sparse.shape[0] * X_train_sparse.shape[1]
    nnz_train = int(X_train_sparse.nnz)
    sparsity_pct = round(100.0 * (1.0 - (nnz_train / max(1, total_cells_train))), 4)

    sparse_mem_bytes = int(
        X_train_sparse.data.nbytes + X_train_sparse.indices.nbytes + X_train_sparse.indptr.nbytes
    )
    dense_mem_bytes = int(total_cells_train * 8)  # float64 = 8 bytes

    # Detalle de cardinalidad por variable categórica
    cat_summary: Dict[str, Any] = {}
    if categorical_cols:
        grouper: RareCategoryGrouper = preprocessor.named_transformers_["cat"].named_steps["rare_grouper"]
        for idx, col_name in enumerate(categorical_cols):
            stat = grouper.stats_[idx] if idx < len(grouper.stats_) else {}
            cat_summary[col_name] = {
                "original_categories": stat.get("original_unique", 0),
                "retained_categories": stat.get("kept_unique", 0),
                "grouped_into_otros": stat.get("grouped_rare_count", 0),
            }

    total_categories_after = sum(v["retained_categories"] for v in cat_summary.values())

    summary = {
        "target_column": resolved_target,
        "dimensions_before": {"rows": rows_before, "columns": cols_before},
        "dimensions_after_cleaning": {"rows": int(cleaned.shape[0]), "raw_predictor_columns": len(raw_predictor_cols)},
        "dimensions_after_encoding": {
            "train_rows": int(X_train_sparse.shape[0]),
            "test_rows": int(X_test_sparse.shape[0]),
            "features_generated": int(X_train_sparse.shape[1]),
        },
        "dropped_null_target": int(dropped_null_target),
        "duplicates_removed": int(duplicates_removed),
        "excluded_leakage_columns": [c for c in cleaned.columns if c.upper() in LEAKAGE_COLUMN_TOKENS],
        "categorical_columns_used": categorical_cols,
        "numeric_columns_used": numeric_cols,
        "cardinality_summary": cat_summary,
        "total_categories_retained": int(total_categories_after),
        "matrix_format": "scipy.sparse.csr_matrix",
        "nnz_train": nnz_train,
        "sparsity_percentage": sparsity_pct,
        "preprocessing_time_ms": elapsed_ms,
        "memory_sparse_kb": round(sparse_mem_bytes / 1024.0, 2),
        "memory_dense_equivalent_kb": round(dense_mem_bytes / 1024.0, 2),
        "memory_savings_pct": round(100.0 * (1.0 - sparse_mem_bytes / max(1, dense_mem_bytes)), 2),
        "rare_category_min_freq": min_freq,
        "high_cardinality_top_k": top_k,
        "stratified_split": can_stratify,
    }

    return {
        "summary": summary,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "X_train_sparse": X_train_sparse,
        "X_test_sparse": X_test_sparse,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "y_train": y_train.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "raw_predictor_cols": raw_predictor_cols,
        "target_col": resolved_target,
    }
