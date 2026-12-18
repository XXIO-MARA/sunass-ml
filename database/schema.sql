-- Esquema de base de datos PostgreSQL para SUNASS-ML
-- Caso 8: Categorización y Enrutamiento Automático de Reclamos en Servicios de Saneamiento

CREATE TABLE IF NOT EXISTS app_users (
    id BIGSERIAL PRIMARY KEY,
    username VARCHAR(80) UNIQUE NOT NULL,
    full_name VARCHAR(150) NOT NULL,
    role VARCHAR(40) NOT NULL DEFAULT 'ANALYST',
    password_hash VARCHAR(255) NOT NULL,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS dataset_runs (
    id BIGSERIAL PRIMARY KEY,
    filename VARCHAR(255) NOT NULL,
    file_type VARCHAR(20) NOT NULL,
    row_count INTEGER NOT NULL,
    col_count INTEGER NOT NULL,
    null_count INTEGER NOT NULL,
    duplicate_count INTEGER NOT NULL,
    target_column VARCHAR(100) NOT NULL,
    summary_json TEXT NOT NULL,
    uploaded_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS training_runs (
    id BIGSERIAL PRIMARY KEY,
    dataset_run_id BIGINT REFERENCES dataset_runs(id) ON DELETE SET NULL,
    target_column VARCHAR(100) NOT NULL,
    winning_algorithm VARCHAR(100) NOT NULL,
    winning_reason TEXT,
    train_rows INTEGER NOT NULL,
    test_rows INTEGER NOT NULL,
    features_generated INTEGER NOT NULL,
    matrix_sparsity_pct DOUBLE PRECISION NOT NULL,
    preprocessing_time_ms DOUBLE PRECISION NOT NULL,
    preprocessing_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    robustness_json TEXT,
    explainability_json TEXT,
    model_artifact_path VARCHAR(500),
    executed_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS claim_classifications (
    id BIGSERIAL PRIMARY KEY,
    training_run_id BIGINT REFERENCES training_runs(id) ON DELETE SET NULL,
    expediente VARCHAR(100) NOT NULL,
    empresa_prestadora VARCHAR(255) NOT NULL,
    fecha_referencia VARCHAR(20),
    extra_fields_json TEXT,
    algorithm_used VARCHAR(100) NOT NULL,
    predicted_category VARCHAR(150) NOT NULL,
    confidence DOUBLE PRECISION,
    routing_suggestion TEXT NOT NULL,
    explanation_json TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS perturbation_runs (
    id BIGSERIAL PRIMARY KEY,
    training_run_id BIGINT REFERENCES training_runs(id) ON DELETE SET NULL,
    scenario_type VARCHAR(80) NOT NULL,
    target_feature VARCHAR(100) NOT NULL,
    perturbation_rate DOUBLE PRECISION NOT NULL,
    most_stable_algorithm VARCHAR(100) NOT NULL,
    results_json TEXT NOT NULL,
    executed_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_training_runs_executed_at ON training_runs(executed_at DESC);
CREATE INDEX IF NOT EXISTS idx_claim_classifications_created_at ON claim_classifications(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_perturbation_runs_executed_at ON perturbation_runs(executed_at DESC);
