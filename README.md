# DigitVision | Taller 2 · Servicio de inferencia

**Guillermo Fernández · MMIA 6024**  
[Reproducción](semana2/README.md) · [Laboratorio ejecutado](semana2/DigitVision_Semana2_MLOps.ipynb) · [Dashboard](semana2/DigitVision_Dashboard.ipynb) · [Ficha del modelo](semana2/MODEL_CARD.md)

Desde la raíz, sigue la guía de semana2. El proyecto incluye los datos de seguimiento y el modelo de origen del Taller 1 para uso autorizado. Conserva la estructura de carpetas. La API usa el puerto 8003 y Docker publica el puerto 8004.

## Evidencias del Taller 2

| Criterio | Archivos y resultados |
|---|---|
| Datos y código | [Descriptor y SHA-256](semana2/datos.json) · [Recuperación](semana2/preparar.py) · Commit del código de preparación `4dbf153` |
| Linaje | [Manifiesto](semana2/release/manifest.json) · `models:/DigitVision/1` · Run `566b4d536513463196ab34aae10e2396` |
| API | [FastAPI y esquema Pydantic](semana2/app/main.py) · [Respuesta local](semana2/evidencias/http.json) |
| Docker | [Dockerfile](semana2/Dockerfile) · [Dependencias](semana2/requirements-serving.lock) · [Respuesta del contenedor](semana2/evidencias/docker.json) |
| Pruebas y gobernanza | [11 pruebas aprobadas](semana2/evidencias/pytest.txt) · [Código de pruebas](semana2/tests/test_api.py) · [Límites de uso](semana2/MODEL_CARD.md) · [Uso de IAG](semana2/README.md#evidencia-y-uso-de-iag) |

Ambos servicios predijeron 7 para la imagen de referencia, indicaron la versión 1 y rechazaron una lista vacía con HTTP 422. Las [capturas](semana2/evidencias/capturas) complementan los resultados.

Para la revisión autorizada, quien tenga acceso al repositorio puede recuperar [el archivo de MLflow](tracking_DigitVision.zip) y [los artefactos originales](exports/) al clonar el proyecto. Sigue la guía de reproducción para verificar las huellas antes de cargar el modelo.

---

# DigitVision | Clasificación de dígitos manuscritos

**MMIA 6024 · Semana 1** · Scikit-learn y MLflow

**Nombre:Guillermo Fernandez**

El objetivo es identificar un dígito del 0 al 9 en una imagen de 8 × 8 píxeles. [El notebook ejecutado](DigitVision.ipynb) incluye análisis exploratorio, nueve configuraciones, comparación por API, recuperación desde MLflow e inferencia. La entrega adapta el laboratorio 05 corregido.

![Muestras reales por clase](evidence/muestras.png)

## Arquitectura del experimento

```mermaid
flowchart TD
    A["UCI Digits · 1.797 imágenes"] --> B["Calidad, SHA-256 y división estratificada"]
    B --> C["Entrenamiento · 1.078"]
    B --> D["Validación · 359"]
    B --> E["Prueba reservada · 360"]
    C --> F["Pipeline ajustado solo en entrenamiento"]
    F --> G["Regresión logística · 3"]
    F --> H["Random Forest · 3"]
    F --> I["SVM · 3"]
    G --> J["MLflow · 9 candidatos"]
    H --> J
    I --> J
    D --> J
    J --> K["Selección por F1 macro de validación"]
    K --> L["Recuperación del pipeline elegido"]
    L --> M["Evaluación final"]
    E --> M
    M --> N["Exportación y prueba de inferencia"]
```

## Resultado de referencia

El lote HTTP `c8a806a41490` pertenece al experimento `DigitVision_Classification2` (ID original 5). El run padre es `495ea8133dc14cc7a1b71a60b7a0c2ad`. El [CSV de comparación](exports/model_comparison.csv) vincula cada candidato con su run y su modelo. El lote contiene 1 padre, 3 familias y 9 candidatos.

| Mejor configuración de cada familia | F1 macro de validación | KiB | ms por imagen |
|---|---:|---:|---:|
| SVM_Standard | 98,0424 % | 386,82 | 0,464 |
| Forest_Standard | 97,4950 % | 3524,55 | 1,407 |
| Linear_WeakRegularization | 96,9229 % | 9,49 | 0,418 |

Priorizamos el F1 macro porque otorga el mismo peso a cada dígito. Los desempates usan tamaño, latencia y nombre. SVM_Standard (RBF, C = 1, gamma = scale, 620 vectores de soporte) superó a SVM_Flexible por solo 0,0038 puntos porcentuales. Ambos acertaron 352 de 359 casos. El modelo lineal ahorra 377,33 KiB con 1,12 puntos menos de F1. Las latencias son mediciones locales sin red.

![Comparación de F1](reports/f1_validacion.png)

[Latencia individual](reports/latencia.png) · [Rendimiento y tamaño](reports/f1_tamano.png) · [Tiempo de ajuste](evidence/tiempo.png)

En prueba, SVM_Standard acertó **355 de 360** imágenes (98,61 % de exactitud y 98,61 % de F1 macro). Tres errores fueron falsos positivos del dígito 4. El modelo reconoció el 7 dibujado manualmente y confundió el 0 con un 4. Las imágenes de otras fuentes requieren validación adicional.

![Cinco errores del conjunto reservado](evidence/errores_prueba.png)

[Matriz de confusión](evidence/matriz_prueba.png) · [Informe por clase](exports/test_report.json) · [Dibujos de prueba](evidence/inferencia.png)

## Datos y prevención de fuga

Alpaydin, E. y Kaynak, C. (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Usamos la partición de prueba de UCI incluida en sklearn.datasets.load_digits y la repartimos para esta actividad. El protocolo difiere del original.

Convertimos 64 intensidades de 0 a 16 y la etiqueta a enteros. El CSV se genera en UTF-8, con saltos LF, sin índice y con digit al final. SHA-256 de la tabla generada

`592cc047d0a1cc7fdef9fd724514209dcb45a80aa147dc3ab375e3e1a9a380f4`

[Calidad y distribución](exports/data_quality.json) · 1.797 imágenes, cero faltantes y cero duplicados. Con semilla 42 se separaron 1.078 para entrenamiento, 359 para validación y 360 para prueba estratificada. No hay identificadores para separar por autor. El pipeline descarta cuatro píxeles constantes y aprende la escala solo en entrenamiento. Los bosques omiten el escalamiento. Los datos completos y numéricos no requieren imputación ni codificación categórica.

## Instalación y verificación sin servidor

Desde la raíz del repositorio, en macOS o Linux, usa Python 3.11 para instalar las versiones fijadas con pip. El entrenamiento original se realizó con Python 3.12.2 en Anaconda. Las versiones utilizadas se conservan en [metadatos](exports/model_metadata.json). La instalación limpia en Python 3.11 queda por verificar.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verificar.py
```

## Explorar el lote original sin entrenar

El [respaldo de MLflow](tracking_DigitVision.zip) contiene la base SQLite del experimento 5, sus 13 ejecuciones, los nueve modelos con firmas y ejemplos, métricas, parámetros, datos y artefactos. Se sustituyeron identificadores personales y rutas locales en los metadatos de la copia. La base original permanece intacta.

Con el entorno activado, ejecuta desde la raíz del repositorio. Usa una carpeta nueva para conservar la copia intacta. El puerto 5002 separa esta consulta del entrenamiento en el puerto 5000.

```bash
mkdir revision_mlflow
python -m zipfile -e tracking_DigitVision.zip revision_mlflow
cd revision_mlflow
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./artifacts --host 127.0.0.1 --port 5002
```

Abre el [experimento 5](http://127.0.0.1:5002/#/experiments/5) y usa el filtro de la [guía de evidencias](evidence/MLflow.md). Las direcciones locales solo funcionan mientras el servidor correspondiente está activo. Para entrenar de nuevo, vuelve a la raíz en otra terminal.

| Evidencia | Ubicación en el lote |
|---|---|
| Comparación | Nueve runs con el rol candidate y el archivo comparison/model_comparison.csv del padre |
| Evaluación | SVM_Standard → Artifacts → validation |
| Firma e inicio de inferencia | Modelo de SVM_Standard → MLmodel e input_example.json |
| Prueba final | DigitVision_c8a806a41490 → Artifacts → test |

## Reproducir el tracking

Los enlaces localhost de las salidas son locales. Esta entrega incluye las salidas y archivos portátiles. Para obtener un tracking independiente, inicia el siguiente servidor en la carpeta del repositorio. Una base nueva genera identificadores nuevos.

**Terminal A** con el entorno activado

```bash
mkdir -p digitvision/tracking
mlflow server --backend-store-uri sqlite:///digitvision/tracking/mlflow.db --artifacts-destination ./digitvision/tracking/artifacts --host 127.0.0.1 --port 5000
```

**Terminal B** en la misma carpeta

```bash
source .venv/bin/activate
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python -m jupyterlab
```

Si el puerto está ocupado, cambia el puerto en ambas terminales. Ejecuta DigitVision.ipynb en orden con el kernel del entorno. Las nuevas exportaciones quedan en digitvision/exports por lote y las evidencias entregadas en exports se conservan. Los tiempos varían. Los tres gráficos adicionales se calcularon desde el CSV después de la ejecución original. Al repetir el notebook se guardan bajo export/reports en el padre.

[Cómo comparar runs y tomar capturas opcionales](evidence/MLflow.md)

## Uso de inteligencia artificial generativa

Se utilizó IA generativa como apoyo para estructurar el código, preparar visualizaciones, y revisar la metodología. 

## Taller 2

[DigitVision con MLflow Model Registry, FastAPI, Docker y dashboard](semana2/README.md)
