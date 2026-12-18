package pe.gob.sunass.ml;

import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.not;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.springframework.test.web.client.ExpectedCount.times;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.method;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withStatus;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.client.ClientHttpRequestFactory;
import org.springframework.test.context.TestPropertySource;
import org.springframework.test.util.ReflectionTestUtils;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.web.client.RestTemplate;
import pe.gob.sunass.ml.service.MlClientService;

@SpringBootTest
@AutoConfigureMockMvc
@TestPropertySource(properties = {
    "spring.datasource.url=jdbc:h2:mem:sunass_unit_test;MODE=PostgreSQL;DATABASE_TO_LOWER=TRUE",
    "sunass.ml.service-url=http://127.0.0.1:19999"
})
class SunassMlApplicationTests {

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private RestTemplate restTemplate;

    @Autowired
    private MlClientService mlClientService;

    @Test
    void contextLoadsAndHealthEndpointWorks() throws Exception {
        mockMvc.perform(get("/api/health"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.javaWebStatus").value("UP"));
    }

    @Test
    void reportEndpointsGenerateValidBytes() throws Exception {
        mockMvc.perform(get("/api/reports/pdf"))
                .andExpect(status().isOk());
        mockMvc.perform(get("/api/reports/excel"))
                .andExpect(status().isOk());
    }

    @Test
    void renderUrlNormalizedToHttpsAndHtml502SanitizedWithoutRawHtml() throws Exception {
        String originalUrl = (String) ReflectionTestUtils.getField(mlClientService, "mlServiceUrl");
        ClientHttpRequestFactory originalFactory = restTemplate.getRequestFactory();
        try {
            ReflectionTestUtils.setField(mlClientService, "mlServiceUrl", "http://sunass-ml-python.onrender.com/");
            assertEquals("https://sunass-ml-python.onrender.com", mlClientService.getConfiguredUrl());

            ReflectionTestUtils.setField(mlClientService, "mlServiceUrl", "sunass-ml-python.onrender.com");
            assertEquals("https://sunass-ml-python.onrender.com", mlClientService.getConfiguredUrl());

            MockRestServiceServer server = MockRestServiceServer.bindTo(restTemplate).build();
            String render502Html = "<!DOCTYPE html><html><head><title>502</title><style>body{}</style></head><body>Bad Gateway</body></html>";
            server.expect(times(3), requestTo("https://sunass-ml-python.onrender.com/api/ml/predict"))
                    .andExpect(method(HttpMethod.POST))
                    .andRespond(withStatus(HttpStatus.BAD_GATEWAY).contentType(MediaType.TEXT_HTML).body(render502Html));

            mockMvc.perform(post("/api/ml/predict")
                            .contentType(MediaType.APPLICATION_JSON)
                            .content("{\"expediente\":\"001-2024-SUNASS-TRASS-SALA1\",\"empresa_prestadora\":\"SEDAPAL\",\"fecha_referencia\":\"20240115\"}"))
                    .andExpect(status().isBadGateway())
                    .andExpect(jsonPath("$.error").value(containsString("HTTP 502")))
                    .andExpect(jsonPath("$.error").value(not(containsString("<!DOCTYPE"))))
                    .andExpect(jsonPath("$.error").value(not(containsString("<style>"))));

            server.verify();
        } finally {
            restTemplate.setRequestFactory(originalFactory);
            ReflectionTestUtils.setField(mlClientService, "mlServiceUrl", originalUrl);
        }
    }

    @Test
    void predictRetriesTransient502AndSucceedsWhenPythonRecovers() throws Exception {
        String originalUrl = (String) ReflectionTestUtils.getField(mlClientService, "mlServiceUrl");
        ClientHttpRequestFactory originalFactory = restTemplate.getRequestFactory();
        try {
            ReflectionTestUtils.setField(mlClientService, "mlServiceUrl", "https://sunass-ml-python.onrender.com");
            MockRestServiceServer server = MockRestServiceServer.bindTo(restTemplate).build();
            server.expect(times(1), requestTo("https://sunass-ml-python.onrender.com/api/ml/predict"))
                    .andExpect(method(HttpMethod.POST))
                    .andRespond(withStatus(HttpStatus.BAD_GATEWAY).contentType(MediaType.TEXT_HTML).body("<!DOCTYPE html><title>502</title>"));
            server.expect(times(1), requestTo("https://sunass-ml-python.onrender.com/api/ml/predict"))
                    .andExpect(method(HttpMethod.POST))
                    .andRespond(withSuccess(
                            "{\"algorithm_used\":\"SVM Lineal\",\"predicted_category\":\"SALA_1\",\"confidence\":0.91,\"routing_suggestion\":\"Sugerencia experimental\",\"local_explanation\":{}}",
                            MediaType.APPLICATION_JSON));

            mockMvc.perform(post("/api/ml/predict")
                            .contentType(MediaType.APPLICATION_JSON)
                            .content("{\"expediente\":\"001-2024-SUNASS-TRASS-SALA1\",\"empresa_prestadora\":\"SEDAPAL\"}"))
                    .andExpect(status().isOk())
                    .andExpect(jsonPath("$.predicted_category").value("SALA_1"))
                    .andExpect(jsonPath("$.algorithm_used").value("SVM Lineal"));

            server.verify();
        } finally {
            restTemplate.setRequestFactory(originalFactory);
            ReflectionTestUtils.setField(mlClientService, "mlServiceUrl", originalUrl);
        }
    }
}
