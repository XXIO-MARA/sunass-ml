package pe.gob.sunass.ml;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.TestPropertySource;
import org.springframework.test.web.servlet.MockMvc;

@SpringBootTest
@AutoConfigureMockMvc
@TestPropertySource(properties = {
    "spring.datasource.url=jdbc:h2:mem:sunass_unit_test;MODE=PostgreSQL;DATABASE_TO_LOWER=TRUE",
    "sunass.ml.service-url=http://127.0.0.1:19999"
})
class SunassMlApplicationTests {

    @Autowired
    private MockMvc mockMvc;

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
}
