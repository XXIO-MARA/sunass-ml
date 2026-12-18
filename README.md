# SUNASS-ML — Categorización y Enrutamiento Experimental de Reclamos en Servicios de Saneamiento

**Caso 8:** Sistema web inteligente de Machine Learning basado en el dataset oficial **"Resoluciones emitidas en segunda instancia administrativa a nivel nacional - SUNASS"** del Portal Nacional de Datos Abiertos del Perú.

## 1. Análisis del Dataset Oficial y Diccionario de Datos

Fuente oficial:
`https://www.datosabiertos.gob.pe/dataset/resoluciones-emitidas-en-segunda-instancia-administrativa-nivel-nacional-sunass`

Al inspeccionar el archivo CSV oficial y el libro `DiccionarioDatos_SUNASS.xlsx`:
- **Registros reales:** 4,235 resoluciones emitidas por el Tribunal Administrativo de Resolución de Reclamos de los Servicios de Saneamiento (TRASS) entre el `20231002` y `20231031`.
- **Columnas disponibles:**
  1. `EXPEDIENTE` (Texto/Numérico): Número de expediente de apelación (`2023-XXXXX`, 1 caso `2022-35863A`).
  2. `EMPRESA_PRESTADORA` (Texto): 36 empresas prestadoras / equipos comerciales (variable de alta cardinalidad con 7 categorías poco frecuentes `<= 5` registros).
  3. `NUMERO_RESOLUCION` (Texto): Código de resolución emitida (`...-SUNASS/TRASS/SALA-...`). **Se excluye del entrenamiento por fuga de información (data leakage)**, ya que contiene textualmente la sala resolutiva y se genera al resolver el caso.
  4. `SALA` (Alfanumérico — **Variable Objetivo**):
     - `SALA UNIPERSONAL 1` (1,578 registros — normalizado desde doble espacio `SALA  UNIPERSONAL 1`)
     - `SALA UNIPERSONAL 2` (1,425 registros)
     - `SALA COLEGIADA` (1,232 registros)
  5. `FECHA_RESOLUCION` (Numérico `aaaammdd`): Fecha de emisión.
- **Claridad metodológica:** El dataset oficial no incluye columnas de `LOCALIDAD`, `MATERIA` ni `VOLUMEN_RECLAMADO` (`m3`). Por ello, el sistema realiza una **clasificación experimental** hacia la sala resolutiva (`SALA`) como apoyo para revisión humana y diferencia claramente esta recomendación del enrutamiento institucional oficial completo.

## 2. Arquitectura Tecnológica

```text
SUNASS-ML/
├── data/                        # Dataset oficial CSV y DiccionarioDatos XLSX
├── database/
│   └── schema.sql               # Esquema PostgreSQL (dataset_runs, training_runs, claim_classifications, perturbation_runs)
├── java-web/                    # Aplicación Web Spring Boot 3 (Maven, Java 21, NetBeans)
│   ├── pom.xml
│   ├── nbactions.xml            # Acciones de ejecución/depuración en Apache NetBeans
│   ├── Dockerfile
│   └── src/
├── python-ml/                   # Microservicio REST FastAPI (Scikit-learn, SciPy CSR, Pandas, Joblib)
│   ├── main.py
│   ├── config.py
│   ├── preprocessing/pipeline.py
│   ├── algorithms/trainer.py, robustness.py, explainability.py
│   ├── verify_pipeline.py
│   ├── requirements.txt
│   └── Dockerfile
├── docker-compose.yml           # Orquestación local PostgreSQL + Python ML + Java Web
├── render.yaml                  # Blueprint de despliegue en Render
└── .env.example
```

## 3. Ejecución Local (Apache NetBeans + Python)

### Paso 1: Iniciar el microservicio Python ML
```powershell
cd python-ml
pip install -r requirements.txt
python main.py
```
El servicio quedará disponible en `http://localhost:8000` (documentación Swagger en `/docs`).

### Paso 2: Abrir y ejecutar `java-web` desde Apache NetBeans
1. En Apache NetBeans: **File → Open Project...** y seleccionar la carpeta `SUNASS-ML/java-web`.
2. Verificar que el proyecto use **JDK 21** (o superior compatible).
3. Por defecto (`application.yml`), la aplicación usa base de datos embebida H2 en modo compatible PostgreSQL para ejecución inmediata sin configuración externa, o bien PostgreSQL configurando `SPRING_DATASOURCE_URL`, `SPRING_DATASOURCE_USERNAME`, `SPRING_DATASOURCE_PASSWORD` y `SPRING_DATASOURCE_DRIVER=org.postgresql.Driver`.
4. Presionar **Run Project (F6)** en NetBeans o ejecutar `mvn spring-boot:run`.
5. Abrir `http://localhost:8080` en el navegador.

## 4. Ejecución con Docker Compose (PostgreSQL + Python + Java)

```bash
cp .env.example .env
docker compose up --build
```
- Web UI y API Java: `http://localhost:8080`
- Servicio Python ML: `http://localhost:8000`
- PostgreSQL: `localhost:5432` (`sunass_ml`)

## 5. Despliegue en la Nube (Render) para URL Pública

El repositorio incluye `render.yaml` con los 3 recursos requeridos:
1. Base de datos gestionada PostgreSQL (`sunass-ml-db`, plan `free`).
2. Servicio web Docker `sunass-ml-python` (`./python-ml/Dockerfile`, healthcheck `/health`).
3. Servicio web Docker `sunass-ml-web` (`./java-web/Dockerfile`, healthcheck `/api/health`).

### Pasos en Render:
1. Subir la carpeta `SUNASS-ML` a un repositorio de GitHub.
2. En el panel de Render: **New → Blueprint** y seleccionar el repositorio.
3. Render detectará `render.yaml`, aprovisionará PostgreSQL y construirá ambos contenedores Docker conectando automáticamente `SPRING_DATASOURCE_URL`, `APP_API_KEY` y `ML_SERVICE_URL`.
4. En el plan gratuito (`free`) de Render no está habilitada la red privada interna (`hostport`), por lo que `ML_SERVICE_URL` en `sunass-ml-web` debe apuntar a la **URL pública HTTPS** de `sunass-ml-python` (por ejemplo `https://sunass-ml-python.onrender.com`, ajustándola si Render añade un sufijo aleatorio).
5. Al finalizar el despliegue, Render asignará una URL pública HTTPS al servicio `sunass-ml-web` (por ejemplo `https://sunass-ml-web.onrender.com`).

> Nota sobre memoria en plan gratuito: el `Dockerfile` de Java limita el heap con `-Xmx384m` y el servicio Python conserva matrices dispersas `scipy.sparse.csr_matrix` para mantenerse dentro del límite de 512 MB de RAM.
