package pe.gob.sunass.ml;

import java.net.URI;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * Aplicación principal Spring Boot para SUNASS-ML.
 * Caso 8: Categorización y enrutamiento automático de reclamos en servicios de saneamiento.
 */
@SpringBootApplication
public class SunassMlApplication {

    public static void main(String[] args) {
        normalizeRenderDatabaseEnv();
        SpringApplication.run(SunassMlApplication.class, args);
    }

    /**
     * Convierte URLs estilo postgres:// o postgresql:// (usadas por Render) a jdbc:postgresql://.
     */
    private static void normalizeRenderDatabaseEnv() {
        String rawUrl = System.getenv("SPRING_DATASOURCE_URL");
        if (rawUrl == null || rawUrl.isBlank()) {
            rawUrl = System.getenv("DATABASE_URL");
        }
        if (rawUrl != null && (rawUrl.startsWith("postgres://") || rawUrl.startsWith("postgresql://"))) {
            try {
                URI uri = URI.create(rawUrl);
                String jdbc = "jdbc:postgresql://" + uri.getHost()
                        + (uri.getPort() > 0 ? ":" + uri.getPort() : "")
                        + uri.getPath();
                System.setProperty("spring.datasource.url", jdbc);
                System.setProperty("spring.datasource.driver-class-name", "org.postgresql.Driver");
                if (uri.getUserInfo() != null && uri.getUserInfo().contains(":")) {
                    String[] creds = uri.getUserInfo().split(":", 2);
                    System.setProperty("spring.datasource.username", creds[0]);
                    System.setProperty("spring.datasource.password", creds[1]);
                }
            } catch (Exception ignored) {
            }
        }
    }
}
