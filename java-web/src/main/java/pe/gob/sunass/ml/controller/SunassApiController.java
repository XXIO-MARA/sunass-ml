package pe.gob.sunass.ml.controller;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.*;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;
import pe.gob.sunass.ml.entity.ClaimClassification;
import pe.gob.sunass.ml.entity.DatasetRun;
import pe.gob.sunass.ml.entity.PerturbationRun;
import pe.gob.sunass.ml.entity.TrainingRun;
import pe.gob.sunass.ml.repository.ClaimClassificationRepository;
import pe.gob.sunass.ml.repository.DatasetRunRepository;
import pe.gob.sunass.ml.repository.PerturbationRunRepository;
import pe.gob.sunass.ml.repository.TrainingRunRepository;
import pe.gob.sunass.ml.service.MlClientService;
import pe.gob.sunass.ml.service.ReportService;

/**
 * Controlador REST principal de la aplicación web SUNASS-ML.
 * Orquesta validación de archivos, comunicación con el microservicio Python ML,
 * persistencia en base de datos y generación de reportes PDF/Excel.
 */
@RestController
@RequestMapping("/api")
public class SunassApiController {

    private static final Logger log = LoggerFactory.getLogger(SunassApiController.class);

    private final MlClientService mlClient;
    private final ReportService reportService;
    private final DatasetRunRepository datasetRepo;
    private final TrainingRunRepository trainingRepo;
    private final ClaimClassificationRepository claimRepo;
    private final PerturbationRunRepository perturbationRepo;
    private final ObjectMapper objectMapper;

    @Value("${sunass.ml.admin-token:}")
    private String adminToken;

    public SunassApiController(
            MlClientService mlClient,
            ReportService reportService,
            DatasetRunRepository datasetRepo,
            TrainingRunRepository trainingRepo,
            ClaimClassificationRepository claimRepo,
            PerturbationRunRepository perturbationRepo,
            ObjectMapper objectMapper) {
        this.mlClient = mlClient;
        this.reportService = reportService;
        this.datasetRepo = datasetRepo;
        this.trainingRepo = trainingRepo;
        this.claimRepo = claimRepo;
        this.perturbationRepo = perturbationRepo;
        this.objectMapper = objectMapper;
    }

    private void checkAdminToken(String token) {
        if (adminToken != null && !adminToken.isBlank() && !adminToken.equals(token)) {
            throw new SecurityException("Token de autorización administrativo inválido.");
        }
    }

    @GetMapping("/health")
    public ResponseEntity<Map<String, Object>> health() {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("javaWebStatus", "UP");
        try {
            Map<String, Object> pyHealth = new LinkedHashMap<>(mlClient.health());
            pyHealth.putIfAbsent("serviceUrl", mlClient.getConfiguredUrl());
            out.put("pythonMl", pyHealth);
        } catch (Exception ex) {
            Map<String, Object> down = new LinkedHashMap<>();
            down.put("status", "DOWN");
            down.put("serviceUrl", mlClient.getConfiguredUrl());
            down.put("error", ex.getMessage() != null ? ex.getMessage() : "Servicio Python ML no disponible.");
            out.put("pythonMl", down);
        }
        return ResponseEntity.ok(out);
    }

    @GetMapping("/dashboard")
    public ResponseEntity<Map<String, Object>> dashboard() {
        Map<String, Object> out = new LinkedHashMap<>();
        Optional<DatasetRun> lastDs = datasetRepo.findTopByOrderByUploadedAtDesc();
        Optional<TrainingRun> lastTr = trainingRepo.findTopByOrderByExecutedAtDesc();

        out.put("latestDataset", lastDs.map(this::datasetSummaryView).orElse(null));
        out.put("latestTraining", lastTr.map(this::trainingSummaryView).orElse(null));
        out.put("classificationCount", claimRepo.count());
        out.put("perturbationCount", perturbationRepo.count());

        try {
            out.put("mlStatus", mlClient.getStatus());
        } catch (Exception ex) {
            out.put("mlStatus", Map.of("dataset_loaded", false, "models_trained", false, "error", ex.getMessage()));
        }
        return ResponseEntity.ok(out);
    }

    @PostMapping("/dataset/upload")
    public ResponseEntity<Map<String, Object>> uploadDataset(
            @RequestParam("file") MultipartFile file,
            @RequestParam(value = "targetColumn", required = false) String targetColumn,
            @RequestHeader(value = "X-Admin-Token", required = false) String token) throws IOException {
        checkAdminToken(token);
        if (file.isEmpty()) {
            return ResponseEntity.badRequest().body(Map.of("error", "El archivo enviado está vacío."));
        }
        String name = file.getOriginalFilename() != null ? file.getOriginalFilename() : "dataset.csv";
        String lower = name.toLowerCase(Locale.ROOT);
        if (!(lower.endsWith(".csv") || lower.endsWith(".xlsx") || lower.endsWith(".xls"))) {
            return ResponseEntity.badRequest().body(Map.of("error", "Solo se permiten archivos CSV o XLSX."));
        }

        Map<String, Object> audit = mlClient.uploadAndAuditDataset(file, targetColumn);
        DatasetRun saved = persistDatasetRun(audit);
        audit.put("datasetRunId", saved.getId());
        return ResponseEntity.ok(audit);
    }

    @PostMapping("/dataset/load-official")
    public ResponseEntity<Map<String, Object>> loadOfficialDataset(
            @RequestHeader(value = "X-Admin-Token", required = false) String token) throws IOException {
        checkAdminToken(token);
        Path candidate1 = Path.of("data/sunass_resoluciones_oficial.csv");
        Path candidate2 = Path.of("../data/sunass_resoluciones_oficial.csv");
        Path target = Files.exists(candidate1) ? candidate1 : candidate2;
        byte[] bytes;
        if (Files.exists(target)) {
            bytes = Files.readAllBytes(target);
        } else {
            try (var is = getClass().getResourceAsStream("/data/sunass_resoluciones_oficial.csv")) {
                if (is == null) {
                    return ResponseEntity.status(HttpStatus.NOT_FOUND)
                            .body(Map.of("error", "No se encontró el archivo oficial sunass_resoluciones_oficial.csv."));
                }
                bytes = is.readAllBytes();
            }
        }
        Map<String, Object> audit = mlClient.uploadBytesAndAudit(bytes, "sunass_resoluciones_oficial.csv", "SALA");
        DatasetRun saved = persistDatasetRun(audit);
        audit.put("datasetRunId", saved.getId());
        return ResponseEntity.ok(audit);
    }

    @PostMapping("/ml/train")
    public ResponseEntity<Map<String, Object>> trainModels(
            @RequestBody(required = false) Map<String, Object> body,
            @RequestHeader(value = "X-Admin-Token", required = false) String token) throws IOException {
        checkAdminToken(token);
        Map<String, Object> payload = body != null ? body : new LinkedHashMap<>();
        Map<String, Object> result = mlClient.trainModels(payload);

        TrainingRun tr = new TrainingRun();
        datasetRepo.findTopByOrderByUploadedAtDesc().ifPresent(d -> tr.setDatasetRunId(d.getId()));
        tr.setTargetColumn(String.valueOf(result.getOrDefault("target_column", "SALA")));
        tr.setWinningAlgorithm(String.valueOf(result.get("winning_algorithm")));
        tr.setWinningReason(String.valueOf(result.getOrDefault("winning_reason", "")));

        @SuppressWarnings("unchecked")
        Map<String, Object> prep = result.get("preprocessing_summary") instanceof Map<?, ?> m
                ? (Map<String, Object>) m : Map.of();
        @SuppressWarnings("unchecked")
        Map<String, Object> dimsEnc = prep.get("dimensions_after_encoding") instanceof Map<?, ?> m
                ? (Map<String, Object>) m : Map.of();
        tr.setTrainRows(toInt(dimsEnc.get("train_rows")));
        tr.setTestRows(toInt(dimsEnc.get("test_rows")));
        tr.setFeaturesGenerated(toInt(dimsEnc.get("features_generated")));
        tr.setMatrixSparsityPct(toDouble(prep.get("sparsity_percentage")));
        tr.setPreprocessingTimeMs(toDouble(prep.get("preprocessing_time_ms")));

        tr.setPreprocessingJson(objectMapper.writeValueAsString(prep));
        tr.setMetricsJson(objectMapper.writeValueAsString(result.get("metrics")));
        tr.setExplainabilityJson(objectMapper.writeValueAsString(result.get("explainability")));
        tr.setModelArtifactPath(String.valueOf(result.getOrDefault("model_artifact_path", "latest_bundle.joblib")));

        TrainingRun saved = trainingRepo.save(tr);
        result.put("trainingRunId", saved.getId());
        return ResponseEntity.ok(result);
    }

    @PostMapping("/ml/predict")
    public ResponseEntity<Map<String, Object>> predictClaim(
            @RequestBody Map<String, Object> body) throws IOException {
        String expediente = body.get("expediente") != null ? body.get("expediente").toString().trim() : "";
        String empresa = body.get("empresa_prestadora") != null ? body.get("empresa_prestadora").toString().trim() : "";
        if (expediente.isEmpty() || empresa.isEmpty()) {
            return ResponseEntity.badRequest()
                    .body(Map.of("error", "Los campos 'expediente' y 'empresa_prestadora' son obligatorios."));
        }

        Map<String, Object> result = mlClient.predictClaim(body);

        ClaimClassification cc = new ClaimClassification();
        trainingRepo.findTopByOrderByExecutedAtDesc().ifPresent(t -> cc.setTrainingRunId(t.getId()));
        cc.setExpediente(expediente);
        cc.setEmpresaPrestadora(empresa);
        cc.setFechaReferencia(body.get("fecha_referencia") != null ? body.get("fecha_referencia").toString() : "20231031");
        cc.setExtraFieldsJson(objectMapper.writeValueAsString(body.getOrDefault("extra_fields", Map.of())));
        cc.setAlgorithmUsed(String.valueOf(result.get("algorithm_used")));
        cc.setPredictedCategory(String.valueOf(result.get("predicted_category")));
        cc.setConfidence(toDouble(result.get("confidence")));
        cc.setRoutingSuggestion(String.valueOf(result.get("routing_suggestion")));
        cc.setExplanationJson(objectMapper.writeValueAsString(result.get("local_explanation")));
        ClaimClassification saved = claimRepo.save(cc);

        result.put("classificationId", saved.getId());
        return ResponseEntity.ok(result);
    }

    @PostMapping("/ml/robustness")
    public ResponseEntity<Map<String, Object>> runRobustness(
            @RequestBody(required = false) Map<String, Object> body) throws IOException {
        Map<String, Object> payload = body != null ? new LinkedHashMap<>(body) : new LinkedHashMap<>();
        payload.putIfAbsent("target_feature", "EMPRESA_PRESTADORA");
        payload.putIfAbsent("scenario", "all");
        payload.putIfAbsent("perturbation_rate", 0.30);

        Map<String, Object> result = mlClient.runRobustness(payload);

        PerturbationRun pr = new PerturbationRun();
        trainingRepo.findTopByOrderByExecutedAtDesc().ifPresent(t -> {
            pr.setTrainingRunId(t.getId());
            try {
                t.setRobustnessJson(objectMapper.writeValueAsString(result));
                trainingRepo.save(t);
            } catch (Exception ignored) {
            }
        });
        pr.setScenarioType(String.valueOf(payload.get("scenario")));
        pr.setTargetFeature(String.valueOf(result.get("target_feature")));
        pr.setPerturbationRate(toDouble(result.get("perturbation_rate")));
        pr.setMostStableAlgorithm(String.valueOf(result.get("overall_most_stable_algorithm")));
        pr.setResultsJson(objectMapper.writeValueAsString(result));
        PerturbationRun saved = perturbationRepo.save(pr);
        result.put("perturbationRunId", saved.getId());

        return ResponseEntity.ok(result);
    }

    @GetMapping("/ml/explainability")
    public ResponseEntity<Map<String, Object>> explainability() {
        return ResponseEntity.ok(mlClient.getExplainability());
    }

    @GetMapping("/history")
    public ResponseEntity<Map<String, Object>> history() {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("datasets", datasetRepo.findAllByOrderByUploadedAtDesc().stream().map(this::datasetSummaryView).toList());
        out.put("trainings", trainingRepo.findAllByOrderByExecutedAtDesc().stream().map(this::trainingSummaryView).toList());
        out.put("classifications", claimRepo.findAllByOrderByCreatedAtDesc());
        out.put("perturbations", perturbationRepo.findAllByOrderByExecutedAtDesc());
        return ResponseEntity.ok(out);
    }

    @GetMapping("/reports/pdf")
    public ResponseEntity<byte[]> downloadPdf() throws IOException {
        DatasetRun ds = datasetRepo.findTopByOrderByUploadedAtDesc().orElse(null);
        TrainingRun tr = trainingRepo.findTopByOrderByExecutedAtDesc().orElse(null);
        PerturbationRun pr = perturbationRepo.findAllByOrderByExecutedAtDesc().stream().findFirst().orElse(null);
        List<ClaimClassification> claims = claimRepo.findAllByOrderByCreatedAtDesc();

        byte[] pdfBytes = reportService.generatePdfReport(ds, tr, pr, claims);
        return ResponseEntity.ok()
                .header(HttpHeaders.CONTENT_DISPOSITION, "attachment; filename=SUNASS_ML_Informe.pdf")
                .contentType(MediaType.APPLICATION_PDF)
                .body(pdfBytes);
    }

    @GetMapping("/reports/excel")
    public ResponseEntity<byte[]> downloadExcel() throws IOException {
        DatasetRun ds = datasetRepo.findTopByOrderByUploadedAtDesc().orElse(null);
        TrainingRun tr = trainingRepo.findTopByOrderByExecutedAtDesc().orElse(null);
        PerturbationRun pr = perturbationRepo.findAllByOrderByExecutedAtDesc().stream().findFirst().orElse(null);
        List<ClaimClassification> claims = claimRepo.findAllByOrderByCreatedAtDesc();

        byte[] xlsxBytes = reportService.generateExcelReport(ds, tr, pr, claims);
        return ResponseEntity.ok()
                .header(HttpHeaders.CONTENT_DISPOSITION, "attachment; filename=SUNASS_ML_Informe.xlsx")
                .contentType(MediaType.parseMediaType("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"))
                .body(xlsxBytes);
    }

    @ExceptionHandler(MlClientService.MlServiceException.class)
    public ResponseEntity<Map<String, Object>> handleMlServiceError(MlClientService.MlServiceException ex) {
        log.warn("Error de integración ML (status={}): {}", ex.getStatusCode(), ex.getMessage());
        HttpStatus status = HttpStatus.resolve(ex.getStatusCode());
        if (status == null) {
            status = HttpStatus.BAD_GATEWAY;
        }
        return ResponseEntity.status(status).body(Map.of(
                "error", ex.getMessage(),
                "upstreamStatus", ex.getStatusCode()));
    }

    @ExceptionHandler(IllegalStateException.class)
    public ResponseEntity<Map<String, Object>> handleMlError(IllegalStateException ex) {
        log.warn("Error de integración ML: {}", ex.getMessage());
        return ResponseEntity.status(HttpStatus.BAD_REQUEST).body(Map.of("error", ex.getMessage()));
    }

    @ExceptionHandler(SecurityException.class)
    public ResponseEntity<Map<String, Object>> handleSecurityError(SecurityException ex) {
        return ResponseEntity.status(HttpStatus.UNAUTHORIZED).body(Map.of("error", ex.getMessage()));
    }

    @ExceptionHandler(Exception.class)
    public ResponseEntity<Map<String, Object>> handleGenericError(Exception ex) {
        log.error("Error inesperado en controlador SUNASS-ML", ex);
        return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                .body(Map.of("error", "Error interno del servidor: " + ex.getMessage()));
    }

    private DatasetRun persistDatasetRun(Map<String, Object> audit) throws IOException {
        DatasetRun ds = new DatasetRun();
        ds.setFilename(String.valueOf(audit.getOrDefault("filename", "dataset.csv")));
        ds.setFileType(String.valueOf(audit.getOrDefault("file_type", "CSV")));
        ds.setRowCount(toInt(audit.get("row_count")));
        ds.setColCount(toInt(audit.get("col_count")));
        ds.setNullCount(toInt(audit.get("total_nulls")));
        ds.setDuplicateCount(toInt(audit.get("exact_duplicates")));
        ds.setTargetColumn(String.valueOf(audit.getOrDefault("target_column", "SALA")));

        Map<String, Object> compactAudit = new LinkedHashMap<>(audit);
        compactAudit.remove("preview_rows");
        ds.setSummaryJson(objectMapper.writeValueAsString(compactAudit));
        return datasetRepo.save(ds);
    }

    private Map<String, Object> datasetSummaryView(DatasetRun d) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", d.getId());
        m.put("filename", d.getFilename());
        m.put("fileType", d.getFileType());
        m.put("rowCount", d.getRowCount());
        m.put("colCount", d.getColCount());
        m.put("nullCount", d.getNullCount());
        m.put("duplicateCount", d.getDuplicateCount());
        m.put("targetColumn", d.getTargetColumn());
        m.put("uploadedAt", d.getUploadedAt());
        try {
            m.put("summary", objectMapper.readValue(d.getSummaryJson(), new TypeReference<Map<String, Object>>() {}));
        } catch (Exception ignored) {
        }
        return m;
    }

    private Map<String, Object> trainingSummaryView(TrainingRun t) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", t.getId());
        m.put("targetColumn", t.getTargetColumn());
        m.put("winningAlgorithm", t.getWinningAlgorithm());
        m.put("winningReason", t.getWinningReason());
        m.put("trainRows", t.getTrainRows());
        m.put("testRows", t.getTestRows());
        m.put("featuresGenerated", t.getFeaturesGenerated());
        m.put("matrixSparsityPct", t.getMatrixSparsityPct());
        m.put("preprocessingTimeMs", t.getPreprocessingTimeMs());
        m.put("executedAt", t.getExecutedAt());
        try {
            m.put("metrics", objectMapper.readValue(t.getMetricsJson(), new TypeReference<List<Map<String, Object>>>() {}));
            m.put("preprocessing", objectMapper.readValue(t.getPreprocessingJson(), new TypeReference<Map<String, Object>>() {}));
        } catch (Exception ignored) {
        }
        return m;
    }

    private int toInt(Object val) {
        if (val instanceof Number n) return n.intValue();
        try {
            return val != null ? Integer.parseInt(val.toString()) : 0;
        } catch (Exception e) {
            return 0;
        }
    }

    private double toDouble(Object val) {
        if (val instanceof Number n) return n.doubleValue();
        try {
            return val != null ? Double.parseDouble(val.toString()) : 0.0;
        } catch (Exception e) {
            return 0.0;
        }
    }
}
