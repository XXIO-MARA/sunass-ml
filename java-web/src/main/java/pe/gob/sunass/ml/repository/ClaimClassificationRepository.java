package pe.gob.sunass.ml.repository;

import java.util.List;
import org.springframework.data.jpa.repository.JpaRepository;
import pe.gob.sunass.ml.entity.ClaimClassification;

public interface ClaimClassificationRepository extends JpaRepository<ClaimClassification, Long> {
    List<ClaimClassification> findAllByOrderByCreatedAtDesc();
}
