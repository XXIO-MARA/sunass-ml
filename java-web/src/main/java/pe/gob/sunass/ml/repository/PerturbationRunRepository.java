package pe.gob.sunass.ml.repository;

import java.util.List;
import org.springframework.data.jpa.repository.JpaRepository;
import pe.gob.sunass.ml.entity.PerturbationRun;

public interface PerturbationRunRepository extends JpaRepository<PerturbationRun, Long> {
    List<PerturbationRun> findAllByOrderByExecutedAtDesc();
}
