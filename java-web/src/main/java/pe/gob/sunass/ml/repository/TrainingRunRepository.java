package pe.gob.sunass.ml.repository;

import java.util.List;
import java.util.Optional;
import org.springframework.data.jpa.repository.JpaRepository;
import pe.gob.sunass.ml.entity.TrainingRun;

public interface TrainingRunRepository extends JpaRepository<TrainingRun, Long> {
    Optional<TrainingRun> findTopByOrderByExecutedAtDesc();
    List<TrainingRun> findAllByOrderByExecutedAtDesc();
}
