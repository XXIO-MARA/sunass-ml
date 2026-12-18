package pe.gob.sunass.ml.config;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.web.client.RestTemplate;

/**
 * Configuración de beans HTTP y parámetros del cliente REST hacia el servicio Python ML.
 */
@Configuration
public class AppConfig {

    @Value("${sunass.ml.timeout-ms:180000}")
    private int timeoutMs;

    @Bean
    public RestTemplate restTemplate() {
        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(30_000);
        factory.setReadTimeout(timeoutMs);
        return new RestTemplate(factory);
    }
}
