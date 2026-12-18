package pe.gob.sunass.ml.entity;

import jakarta.persistence.*;
import java.time.LocalDateTime;

/**
 * Registro histórico de pruebas de perturbación y robustez (Módulo 7).
 */
@Entity
@Table(name = "perturbation_runs")
public class PerturbationRun {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(name = "training_run_id")
    private Long trainingRunId;

    @Column(name = "scenario_type", nullable = false, length = 80)
    private String scenarioType;

    @Column(name = "target_feature", nullable = false, length = 100)
    private String targetFeature;

    @Column(name = "perturbation_rate", nullable = false)
    private Double perturbationRate;

    @Column(name = "most_stable_algorithm", nullable = false, length = 100)
    private String mostStableAlgorithm;

    @Column(name = "results_json", nullable = false, columnDefinition = "TEXT")
    private String resultsJson;

    @Column(name = "executed_at", nullable = false)
    private LocalDateTime executedAt = LocalDateTime.now();

    public Long getId() { return id; }
    public void setId(Long id) { this.id = id; }

    public Long getTrainingRunId() { return trainingRunId; }
    public void setTrainingRunId(Long trainingRunId) { this.trainingRunId = trainingRunId; }

    public String getScenarioType() { return scenarioType; }
    public void setScenarioType(String scenarioType) { this.scenarioType = scenarioType; }

    public String getTargetFeature() { return targetFeature; }
    public void setTargetFeature(String targetFeature) { this.targetFeature = targetFeature; }

    public Double getPerturbationRate() { return perturbationRate; }
    public void setPerturbationRate(Double perturbationRate) { this.perturbationRate = perturbationRate; }

    public String getMostStableAlgorithm() { return mostStableAlgorithm; }
    public void setMostStableAlgorithm(String mostStableAlgorithm) { this.mostStableAlgorithm = mostStableAlgorithm; }

    public String getResultsJson() { return resultsJson; }
    public void setResultsJson(String resultsJson) { this.resultsJson = resultsJson; }

    public LocalDateTime getExecutedAt() { return executedAt; }
    public void setExecutedAt(LocalDateTime executedAt) { this.executedAt = executedAt; }
}
