package pe.gob.sunass.ml.entity;

import jakarta.persistence.*;
import java.time.LocalDateTime;

/**
 * Registro histórico de ejecuciones de entrenamiento y evaluación de los 3 algoritmos.
 */
@Entity
@Table(name = "training_runs")
public class TrainingRun {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(name = "dataset_run_id")
    private Long datasetRunId;

    @Column(name = "target_column", nullable = false, length = 100)
    private String targetColumn;

    @Column(name = "winning_algorithm", nullable = false, length = 100)
    private String winningAlgorithm;

    @Column(name = "winning_reason", columnDefinition = "TEXT")
    private String winningReason;

    @Column(name = "train_rows", nullable = false)
    private Integer trainRows;

    @Column(name = "test_rows", nullable = false)
    private Integer testRows;

    @Column(name = "features_generated", nullable = false)
    private Integer featuresGenerated;

    @Column(name = "matrix_sparsity_pct", nullable = false)
    private Double matrixSparsityPct;

    @Column(name = "preprocessing_time_ms", nullable = false)
    private Double preprocessingTimeMs;

    @Column(name = "preprocessing_json", nullable = false, columnDefinition = "TEXT")
    private String preprocessingJson;

    @Column(name = "metrics_json", nullable = false, columnDefinition = "TEXT")
    private String metricsJson;

    @Column(name = "robustness_json", columnDefinition = "TEXT")
    private String robustnessJson;

    @Column(name = "explainability_json", columnDefinition = "TEXT")
    private String explainabilityJson;

    @Column(name = "model_artifact_path", length = 500)
    private String modelArtifactPath;

    @Column(name = "executed_at", nullable = false)
    private LocalDateTime executedAt = LocalDateTime.now();

    public Long getId() { return id; }
    public void setId(Long id) { this.id = id; }

    public Long getDatasetRunId() { return datasetRunId; }
    public void setDatasetRunId(Long datasetRunId) { this.datasetRunId = datasetRunId; }

    public String getTargetColumn() { return targetColumn; }
    public void setTargetColumn(String targetColumn) { this.targetColumn = targetColumn; }

    public String getWinningAlgorithm() { return winningAlgorithm; }
    public void setWinningAlgorithm(String winningAlgorithm) { this.winningAlgorithm = winningAlgorithm; }

    public String getWinningReason() { return winningReason; }
    public void setWinningReason(String winningReason) { this.winningReason = winningReason; }

    public Integer getTrainRows() { return trainRows; }
    public void setTrainRows(Integer trainRows) { this.trainRows = trainRows; }

    public Integer getTestRows() { return testRows; }
    public void setTestRows(Integer testRows) { this.testRows = testRows; }

    public Integer getFeaturesGenerated() { return featuresGenerated; }
    public void setFeaturesGenerated(Integer featuresGenerated) { this.featuresGenerated = featuresGenerated; }

    public Double getMatrixSparsityPct() { return matrixSparsityPct; }
    public void setMatrixSparsityPct(Double matrixSparsityPct) { this.matrixSparsityPct = matrixSparsityPct; }

    public Double getPreprocessingTimeMs() { return preprocessingTimeMs; }
    public void setPreprocessingTimeMs(Double preprocessingTimeMs) { this.preprocessingTimeMs = preprocessingTimeMs; }

    public String getPreprocessingJson() { return preprocessingJson; }
    public void setPreprocessingJson(String preprocessingJson) { this.preprocessingJson = preprocessingJson; }

    public String getMetricsJson() { return metricsJson; }
    public void setMetricsJson(String metricsJson) { this.metricsJson = metricsJson; }

    public String getRobustnessJson() { return robustnessJson; }
    public void setRobustnessJson(String robustnessJson) { this.robustnessJson = robustnessJson; }

    public String getExplainabilityJson() { return explainabilityJson; }
    public void setExplainabilityJson(String explainabilityJson) { this.explainabilityJson = explainabilityJson; }

    public String getModelArtifactPath() { return modelArtifactPath; }
    public void setModelArtifactPath(String modelArtifactPath) { this.modelArtifactPath = modelArtifactPath; }

    public LocalDateTime getExecutedAt() { return executedAt; }
    public void setExecutedAt(LocalDateTime executedAt) { this.executedAt = executedAt; }
}
