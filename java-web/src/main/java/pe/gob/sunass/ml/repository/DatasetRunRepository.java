package pe.gob.sunass.ml.repository;

import java.util.List;
import java.util.Optional;
import org.springframework.data.jpa.repository.JpaRepository;
import pe.gob.sunass.ml.entity.DatasetRun;

public interface DatasetRunRepository extends JpaRepository<DatasetRun, Long> {
    Optional<DatasetRun> findTopByOrderByUploadedAtDesc();
    List<DatasetRun> findAllByOrderByUploadedAtDesc();
}
