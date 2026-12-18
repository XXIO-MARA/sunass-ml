package pe.gob.sunass.ml.service;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;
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

    private static final Pattern HTML_PATTERN =
            Pattern.compile("(?is)<\\s*!doctype|<\\s*html|<\\s*head|<\\s*body|<\\s*style");

    public static class MlServiceException extends IllegalStateException {
        private final int statusCode;

        public MlServiceException(String message, int statusCode, Throwable cause) {
            super(message, cause);
            this.statusCode = statusCode;
        }

        public int getStatusCode() {
            return statusCode;
        }
    }

    public String getConfiguredUrl() {
        return baseUrl();
    }

    private String baseUrl() {
        String u = mlServiceUrl != null && !mlServiceUrl.isBlank()
                ? mlServiceUrl.trim()
                : "http://localhost:8000";
        if (u.startsWith("http://") && u.toLowerCase(Locale.ROOT).contains(".onrender.com")) {
            u = "https://" + u.substring("http://".length());
        } else if (!u.startsWith("http://") && !u.startsWith("https://")) {
            String lower = u.toLowerCase(Locale.ROOT);
            boolean cloudHost = lower.contains(".onrender.com")
                    || lower.contains(".run.app")
                    || lower.contains(".fly.dev")
                    || lower.contains(".railway.app");
            u = (cloudHost ? "https://" : "http://") + u;
        }
        while (u.endsWith("/")) {
            u = u.substring(0, u.length() - 1);
        }
        return u;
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
        return getJson("/health", 0);
    }

    public Map<String, Object> getStatus() {
        return getJson("/api/ml/status", 1);
    }

    public Map<String, Object> getExplainability() {
        return getJson("/api/ml/explainability", 1);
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

    private Map<String, Object> getJson(String path, int maxRetries) {
        HttpEntity<Void> request = new HttpEntity<>(jsonHeaders());
        return executeExchange(baseUrl() + path, HttpMethod.GET, request, maxRetries);
    }

    private Map<String, Object> executeExchange(String url, HttpMethod method, HttpEntity<?> entity) {
        return executeExchange(url, method, entity, 2);
    }

    private Map<String, Object> executeExchange(String url, HttpMethod method, HttpEntity<?> entity, int maxRetries) {
        int attempt = 0;
        while (true) {
            try {
                ResponseEntity<String> response = restTemplate.exchange(url, method, entity, String.class);
                String responseBody = response.getBody();
                if (responseBody == null || responseBody.isBlank()) {
                    return Map.of();
                }
                if (looksLikeHtml(responseBody)) {
                    throw new MlServiceException(
                            "El servicio Python ML (" + baseUrl()
                                    + ") devolvió una página HTML en lugar de JSON (posible redirección o proxy de Render).",
                            HttpStatus.BAD_GATEWAY.value(),
                            null);
                }
                return objectMapper.readValue(responseBody, new TypeReference<>() {});
            } catch (HttpStatusCodeException ex) {
                int rawStatus = ex.getStatusCode().value();
                if (isTransientStatus(rawStatus) && attempt < maxRetries) {
                    attempt++;
                    sleepBackoff(attempt);
                    continue;
                }
                String detail = extractPythonErrorDetail(rawStatus, ex.getResponseBodyAsString());
                int mappedStatus = isTransientStatus(rawStatus) ? rawStatus : Math.max(400, rawStatus);
                throw new MlServiceException(detail, mappedStatus, ex);
            } catch (RestClientException ex) {
                if (attempt < maxRetries && url.startsWith("https://")) {
                    attempt++;
                    sleepBackoff(attempt);
                    continue;
                }
                throw new MlServiceException(
                        "No se pudo conectar con el servicio Python ML en " + baseUrl()
                                + ". Verifique que el servicio Python esté activo y accesible.",
                        HttpStatus.SERVICE_UNAVAILABLE.value(),
                        ex);
            } catch (IOException ex) {
                throw new MlServiceException(
                        "Respuesta JSON inválida del servicio Python ML (" + baseUrl() + ").",
                        HttpStatus.BAD_GATEWAY.value(),
                        ex);
            }
        }
    }

    private boolean isTransientStatus(int statusCode) {
        return statusCode == 502 || statusCode == 503 || statusCode == 504;
    }

    private boolean looksLikeHtml(String body) {
        if (body == null) {
            return false;
        }
        String trimmed = body.stripLeading();
        return trimmed.startsWith("<") && HTML_PATTERN.matcher(trimmed).find();
    }

    private void sleepBackoff(int attempt) {
        try {
            Thread.sleep(attempt * 1500L);
        } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
        }
    }

    private String extractPythonErrorDetail(int statusCode, String body) {
        if (body == null || body.isBlank()) {
            if (isTransientStatus(statusCode)) {
                return "El servicio Python ML (" + baseUrl() + ") no respondió correctamente (HTTP "
                        + statusCode + "). Puede estar despertando, suspendido o con timeout en Render.";
            }
            return "Error HTTP " + statusCode + " en el servicio Python ML.";
        }
        if (looksLikeHtml(body)) {
            if (isTransientStatus(statusCode)) {
                return "El servicio Python ML en " + baseUrl() + " devolvió HTTP " + statusCode
                        + " (Bad Gateway / servicio no disponible o despertando en Render). "
                        + "Verifique en Render que el servicio sunass-ml-python esté en estado Live y con ML_SERVICE_URL apuntando a su URL HTTPS pública.";
            }
            return "El servicio Python ML en " + baseUrl() + " devolvió una respuesta HTML inesperada (HTTP "
                    + statusCode + ") en lugar de JSON.";
        }
        try {
            Map<String, Object> parsed = objectMapper.readValue(body, new TypeReference<>() {});
            Object detail = parsed.get("detail");
            if (detail != null) {
                return detail.toString();
            }
            Object error = parsed.get("error");
            if (error != null) {
                return error.toString();
            }
            Object message = parsed.get("message");
            if (message != null) {
                return message.toString();
            }
        } catch (Exception ignored) {
            // Texto plano no JSON
        }
        String clean = body.replaceAll("\\s+", " ").trim();
        return clean.length() > 350 ? clean.substring(0, 350) + "..." : clean;
    }
}
