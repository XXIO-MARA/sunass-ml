package pe.gob.sunass.ml.entity;

import jakarta.persistence.*;
import java.time.LocalDateTime;

/**
 * Registro histórico de clasificaciones individuales de reclamos.
 */
@Entity
@Table(name = "claim_classifications")
public class ClaimClassification {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(name = "training_run_id")
    private Long trainingRunId;

    @Column(nullable = false, length = 100)
    private String expediente;

    @Column(name = "empresa_prestadora", nullable = false, length = 255)
    private String empresaPrestadora;

    @Column(name = "fecha_referencia", length = 20)
    private String fechaReferencia;

    @Column(name = "extra_fields_json", columnDefinition = "TEXT")
    private String extraFieldsJson;

    @Column(name = "algorithm_used", nullable = false, length = 100)
    private String algorithmUsed;

    @Column(name = "predicted_category", nullable = false, length = 150)
    private String predictedCategory;

    @Column
    private Double confidence;

    @Column(name = "routing_suggestion", nullable = false, columnDefinition = "TEXT")
    private String routingSuggestion;

    @Column(name = "explanation_json", columnDefinition = "TEXT")
    private String explanationJson;

    @Column(name = "created_at", nullable = false)
    private LocalDateTime createdAt = LocalDateTime.now();

    public Long getId() { return id; }
    public void setId(Long id) { this.id = id; }

    public Long getTrainingRunId() { return trainingRunId; }
    public void setTrainingRunId(Long trainingRunId) { this.trainingRunId = trainingRunId; }

    public String getExpediente() { return expediente; }
    public void setExpediente(String expediente) { this.expediente = expediente; }

    public String getEmpresaPrestadora() { return empresaPrestadora; }
    public void setEmpresaPrestadora(String empresaPrestadora) { this.empresaPrestadora = empresaPrestadora; }

    public String getFechaReferencia() { return fechaReferencia; }
    public void setFechaReferencia(String fechaReferencia) { this.fechaReferencia = fechaReferencia; }

    public String getExtraFieldsJson() { return extraFieldsJson; }
    public void setExtraFieldsJson(String extraFieldsJson) { this.extraFieldsJson = extraFieldsJson; }

    public String getAlgorithmUsed() { return algorithmUsed; }
    public void setAlgorithmUsed(String algorithmUsed) { this.algorithmUsed = algorithmUsed; }

    public String getPredictedCategory() { return predictedCategory; }
    public void setPredictedCategory(String predictedCategory) { this.predictedCategory = predictedCategory; }

    public Double getConfidence() { return confidence; }
    public void setConfidence(Double confidence) { this.confidence = confidence; }

    public String getRoutingSuggestion() { return routingSuggestion; }
    public void setRoutingSuggestion(String routingSuggestion) { this.routingSuggestion = routingSuggestion; }

    public String getExplanationJson() { return explanationJson; }
    public void setExplanationJson(String explanationJson) { this.explanationJson = explanationJson; }

    public LocalDateTime getCreatedAt() { return createdAt; }
    public void setCreatedAt(LocalDateTime createdAt) { this.createdAt = createdAt; }
}
