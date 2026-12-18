"""Prueba de integración real Java Spring Boot <-> Python FastAPI <-> Base de Datos."""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PKG_DIR = BASE_DIR / "python-ml" / ".packages"
if PKG_DIR.exists() and str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))
PYTHON_EXE = r"C:\Program Files\LibreOffice\program\python.exe"
JAVA_EXE = r"C:\Program Files\Java\jdk-21.0.10\bin\java.exe"
JAR_PATH = BASE_DIR / "java-web" / "target" / "sunass-ml-web-1.0.0.jar"


def http_json(url: str, method: str = "GET", body: dict | None = None, timeout: int = 120):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_bytes(url: str, timeout: int = 30):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read()


def wait_up(url: str, timeout_s: int = 45):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            st, _ = http_json(url, timeout=3)
            if st == 200:
                return True
        except Exception:
            time.sleep(1.0)
    raise RuntimeError(f"Timeout esperando {url}")


def main():
    if not JAR_PATH.exists():
        raise FileNotFoundError(f"No existe el JAR compilado: {JAR_PATH}")

    env_py = os.environ.copy()
    env_py["ML_PORT"] = "18000"
    env_py["ML_HOST"] = "127.0.0.1"

    env_java = os.environ.copy()
    env_java["SERVER_PORT"] = "18080"
    env_java["ML_SERVICE_URL"] = "http://127.0.0.1:18000"
    env_java["SPRING_DATASOURCE_URL"] = "jdbc:h2:mem:sunass_e2e;MODE=PostgreSQL;DATABASE_TO_LOWER=TRUE"

    py_proc = subprocess.Popen(
        [PYTHON_EXE, str(BASE_DIR / "python-ml" / "main.py")],
        cwd=str(BASE_DIR / "python-ml"),
        env=env_py,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    java_proc = subprocess.Popen(
        [JAVA_EXE, "-Xmx384m", "-jar", str(JAR_PATH)],
        cwd=str(BASE_DIR),
        env=env_java,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        try:
            wait_up("http://127.0.0.1:18000/health", 30)
            wait_up("http://127.0.0.1:18080/api/health", 45)
        except Exception:
            if py_proc.poll() is not None and py_proc.stdout:
                print("PY STDOUT:\n", py_proc.stdout.read().decode("utf-8", errors="replace"))
            if java_proc.poll() is not None and java_proc.stdout:
                print("JAVA STDOUT:\n", java_proc.stdout.read().decode("utf-8", errors="replace"))
            raise
        st, health = http_json("http://127.0.0.1:18080/api/health")
        print("1. Health:", st, health)
        assert health["javaWebStatus"] == "UP"
        assert health["pythonMl"]["status"] == "UP"

        st, audit = http_json("http://127.0.0.1:18080/api/dataset/load-official", method="POST", body={})
        print("2. Dataset oficial:", st, audit["row_count"], audit["col_count"], audit["target_column"])
        assert audit["row_count"] == 4235

        st, train = http_json("http://127.0.0.1:18080/api/ml/train", method="POST", body={})
        print("3. Train:", st, "Ganador:", train["winning_algorithm"])
        assert len(train["metrics"]) == 3

        st, pred = http_json(
            "http://127.0.0.1:18080/api/ml/predict",
            method="POST",
            body={
                "expediente": "2023-54891",
                "empresa_prestadora": "EPS TACNA S.A",
                "fecha_referencia": "20231031",
            },
        )
        print("4. Predict:", st, pred["predicted_category"], pred["confidence"], pred["algorithm_used"])

        st, rob = http_json(
            "http://127.0.0.1:18080/api/ml/robustness",
            method="POST",
            body={"target_feature": "EMPRESA_PRESTADORA", "scenario": "all", "perturbation_rate": 0.30},
        )
        print("5. Robustness:", st, "Más estable:", rob["overall_most_stable_algorithm"])

        st, exp = http_json("http://127.0.0.1:18080/api/ml/explainability")
        print("6. Explainability:", st, "Árbol hojas:", exp["decision_tree"]["n_leaves"])

        st, hist = http_json("http://127.0.0.1:18080/api/history")
        print("7. History:", st, "Trainings:", len(hist["trainings"]), "Claims:", len(hist["classifications"]))
        assert len(hist["trainings"]) >= 1
        assert len(hist["classifications"]) >= 1

        st, ct_pdf, pdf_bytes = http_bytes("http://127.0.0.1:18080/api/reports/pdf")
        print("8. PDF:", st, ct_pdf, len(pdf_bytes), pdf_bytes[:5])
        assert st == 200 and pdf_bytes.startswith(b"%PDF")

        st, ct_xlsx, xlsx_bytes = http_bytes("http://127.0.0.1:18080/api/reports/excel")
        print("9. Excel:", st, ct_xlsx, len(xlsx_bytes), xlsx_bytes[:2])
        assert st == 200 and xlsx_bytes[:2] == b"PK"

        st, html_ct, html_bytes = http_bytes("http://127.0.0.1:18080/")
        print("10. UI HTML:", st, html_ct, len(html_bytes))
        assert st == 200 and b"SUNASS-ML" in html_bytes

        # 11. Test XLSX upload via Python ML endpoint directly to confirm XLSX ingestion works
        import io
        import pandas as pd
        df_sample = pd.read_csv(BASE_DIR / "data" / "sunass_resoluciones_oficial.csv", dtype=str).head(150)
        xlsx_buf = io.BytesIO()
        df_sample.to_excel(xlsx_buf, index=False)
        boundary = "----SUNASSBoundary7MA4YWxkTrZu0gW"
        body_bytes = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="muestra.xlsx"\r\n'
            f"Content-Type: application/vnd.openxmlformats-officedocument.spreadsheetml.sheet\r\n\r\n"
        ).encode("utf-8") + xlsx_buf.getvalue() + f"\r\n--{boundary}--\r\n".encode("utf-8")
        req_xlsx = urllib.request.Request(
            "http://127.0.0.1:18080/api/dataset/upload",
            data=body_bytes,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req_xlsx, timeout=30) as resp_x:
            xlsx_audit = json.loads(resp_x.read().decode("utf-8"))
        print("11. XLSX Upload via Java:", resp_x.status, xlsx_audit["file_type"], xlsx_audit["row_count"])
        assert resp_x.status == 200 and xlsx_audit["file_type"] == "XLSX" and xlsx_audit["row_count"] == 150

        # Re-cargar el dataset oficial completo y reentrenar para dejar el bundle oficial listo
        st, _ = http_json("http://127.0.0.1:18080/api/dataset/load-official", method="POST", body={})
        st, _ = http_json("http://127.0.0.1:18080/api/ml/train", method="POST", body={})
        assert st == 200

        print("\nTODAS LAS PRUEBAS E2E JAVA + PYTHON + DB + XLSX + REPORTES PASARON CORRECTAMENTE.")
    finally:
        java_proc.terminate()
        py_proc.terminate()
        try:
            java_proc.wait(timeout=5)
        except Exception:
            java_proc.kill()
        try:
            py_proc.wait(timeout=5)
        except Exception:
            py_proc.kill()


if __name__ == "__main__":
    main()
