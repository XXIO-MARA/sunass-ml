package pe.gob.sunass.ml.service;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.util.Map;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.*;
import org.springframework.stereotype.Service;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.client.HttpStatusCodeException;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.multipart.MultipartFile;

/**
 * Cliente REST para comunicación JSON / Multipart entre Java Spring Boot y el servicio Python FastAPI.
 */
@Service
public class MlClientService {

    private final RestTemplate restTemplate;
    private final ObjectMapper objectMapper;

    @Value("${sunass.ml.service-url:http://localhost:8000}")
    private String mlServiceUrl;

    @Value("${sunass.ml.api-key:}")
    private String apiKey;

    private String baseUrl() {
        String u = mlServiceUrl != null ? mlServiceUrl.trim() : "http://localhost:8000";
        if (!u.startsWith("http://") && !u.startsWith("https://")) {
            u = "http://" + u;
        }
        return u.endsWith("/") ? u.substring(0, u.length() - 1) : u;
    }

    public MlClientService(RestTemplate restTemplate, ObjectMapper objectMapper) {
        this.restTemplate = restTemplate;
        this.objectMapper = objectMapper;
    }

    private HttpHeaders jsonHeaders() {
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        if (apiKey != null && !apiKey.isBlank()) {
            headers.set("X-API-Key", apiKey);
        }
        return headers;
    }

    public Map<String, Object> health() {
        return getJson("/health");
    }

    public Map<String, Object> getStatus() {
        return getJson("/api/ml/status");
    }

    public Map<String, Object> getExplainability() {
        return getJson("/api/ml/explainability");
    }

    public Map<String, Object> uploadAndAuditDataset(MultipartFile file, String targetColumn) throws IOException {
        return uploadBytesAndAudit(file.getBytes(), file.getOriginalFilename(), targetColumn);
    }

    public Map<String, Object> uploadBytesAndAudit(byte[] bytes, String filename, String targetColumn) {
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.MULTIPART_FORM_DATA);
        if (apiKey != null && !apiKey.isBlank()) {
            headers.set("X-API-Key", apiKey);
        }

        ByteArrayResource resource = new ByteArrayResource(bytes) {
            @Override
            public String getFilename() {
                return filename != null ? filename : "dataset.csv";
            }
        };

        MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("file", resource);
        if (targetColumn != null && !targetColumn.isBlank()) {
            body.add("target_column", targetColumn);
        }

        HttpEntity<MultiValueMap<String, Object>> request = new HttpEntity<>(body, headers);
        return executeExchange(baseUrl() + "/api/ml/dataset/audit", HttpMethod.POST, request);
    }

    public Map<String, Object> trainModels(Map<String, Object> payload) {
        HttpEntity<Map<String, Object>> request = new HttpEntity<>(payload, jsonHeaders());
        return executeExchange(baseUrl() + "/api/ml/train", HttpMethod.POST, request);
    }

    public Map<String, Object> predictClaim(Map<String, Object> payload) {
        HttpEntity<Map<String, Object>> request = new HttpEntity<>(payload, jsonHeaders());
        return executeExchange(baseUrl() + "/api/ml/predict", HttpMethod.POST, request);
    }

    public Map<String, Object> runRobustness(Map<String, Object> payload) {
        HttpEntity<Map<String, Object>> request = new HttpEntity<>(payload, jsonHeaders());
        return executeExchange(baseUrl() + "/api/ml/robustness", HttpMethod.POST, request);
    }

    private Map<String, Object> getJson(String path) {
        HttpEntity<Void> request = new HttpEntity<>(jsonHeaders());
        return executeExchange(baseUrl() + path, HttpMethod.GET, request);
    }

    private Map<String, Object> executeExchange(String url, HttpMethod method, HttpEntity<?> entity) {
        try {
            ResponseEntity<String> response = restTemplate.exchange(url, method, entity, String.class);
            if (response.getBody() == null) {
                return Map.of();
            }
            return objectMapper.readValue(response.getBody(), new TypeReference<>() {});
        } catch (HttpStatusCodeException ex) {
            String detail = extractPythonErrorDetail(ex.getResponseBodyAsString());
            throw new IllegalStateException(detail, ex);
        } catch (RestClientException ex) {
            throw new IllegalStateException(
                    "No se pudo conectar con el servicio Python ML en " + mlServiceUrl + ". Verifique que esté activo.",
                    ex);
        } catch (IOException ex) {
            throw new IllegalStateException("Respuesta JSON inválida del servicio ML.", ex);
        }
    }

    private String extractPythonErrorDetail(String body) {
        if (body == null || body.isBlank()) {
            return "Error en el servicio Python ML.";
        }
        try {
            Map<String, Object> parsed = objectMapper.readValue(body, new TypeReference<>() {});
            Object detail = parsed.get("detail");
            return detail != null ? detail.toString() : body;
        } catch (Exception ignored) {
            return body;
        }
    }
}
