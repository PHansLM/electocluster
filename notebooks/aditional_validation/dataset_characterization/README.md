# Caracterización del dataset electoral

Análisis complementarios de las características y de la calidad observable de la muestra LAPOP Bolivia 2023. Los notebooks relacionan las 40 variables fuente con las 28 características procesadas y distinguen respuestas originales, índices, codificación, faltantes e imputación.

## Contenido y orden

| Notebook | Propósito | Entrada adicional |
| --- | --- | --- |
| [01_feature_characterization.ipynb](01_feature_characterization.ipynb) | Caracterización de las variables, codificación nominal, componentes de índices y límites de representación. | Ninguna. |
| [02_sample_description_and_quality.ipynb](02_sample_description_and_quality.ipynb) | Composición de la muestra, faltantes por causa y etapa, distribuciones, concentración y extremos IQR. | Tabla y registro de finalización generados por el primero. |

Ejecutar cada notebook desde el inicio hasta el final y en este orden. El segundo comprueba que la ficha esté completa y corresponda al mismo DTA, CSV y código de preprocesamiento. Si cambian esas entradas, debe repetirse el primero antes de continuar.

## Requisitos

- Python 3.11 y las dependencias del proyecto, junto con Jupyter e ipykernel para ejecutar notebooks.
- Dataset original obtenido por el usuario en `data/raw/lapop_bolivia_2023.dta`.
- Dataset procesado de referencia en `data/processed/lapop_bolivia_2023_processed.csv`, con 1706 filas, 28 características, sin faltantes y valores entre 0 y 1.

Las rutas se resuelven desde la raíz del proyecto. Puede abrirse Jupyter desde esa raíz o desde la carpeta de los notebooks. Seleccionar el kernel del entorno `.venv311` y guardar los archivos antes de ejecutarlos.

El cuestionario de Bolivia, versión 9.2.3.1, y el informe técnico de AmericasBarometer 2023 constituyen las referencias documentales de categorías, saltos y diseño muestral. Los valores de referencia incluidos se transcribieron en el análisis. El código no extrae información de PDF ni descarga los documentos.

## Ejecución por comando

Desde la raíz del repositorio y con `.venv311` activado:

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=600 notebooks/aditional_validation/dataset_characterization/01_feature_characterization.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=600 notebooks/aditional_validation/dataset_characterization/02_sample_description_and_quality.ipynb
```

`--inplace` conserva las nuevas salidas en estas copias adaptadas. Verificar que el kernel `python3` utilice el entorno del proyecto. Desde un editor, puede seleccionarse directamente ese entorno y utilizar **Ejecutar todo**.

## Resultados y conservación de las entradas

Las salidas se guardan en `results/aditional_validation/dataset_characterization/`:

- `features/`: tabla de las 28 características, mapa de codificación nominal, componentes y revisión descriptiva de índices, tres figuras y síntesis de representación.
- `sample_quality/`: tablas de composición y faltantes, frecuencias, descriptivos, concentración, siete figuras y síntesis de calidad.

Cada carpeta contiene `provenance.json`. Registra las huellas de los datos y del código, la identidad Git disponible, el contenido fuente del notebook y los archivos generados. Su estado pasa de `started` a `completed` al terminar y comprobar que el DTA y el CSV activo permanecen intactos. El segundo notebook requiere el estado `completed` y verifica también la huella de la tabla que consume.

La limpieza y construcción de índices del segundo notebook operan sobre DataFrames en memoria. Las salidas de esta carpeta no sustituyen el dataset procesado activo ni los resultados históricos de `results/revision_investigacion/`.

## Procedencia y alcance

Estas versiones adaptan los cálculos y criterios descriptivos de:

- [02_ficha_metodologica_28_variables.ipynb](../../pruebas_adicionales/02_ficha_metodologica_28_variables.ipynb).
- [03_descripcion_y_calidad_muestra.ipynb](../../pruebas_adicionales/03_descripcion_y_calidad_muestra.ipynb).

Los originales ejecutados permanecen en `pruebas_adicionales` como referencia. La ejecución de las copias adaptadas con el conjunto de referencia reprodujo las tablas y figuras originales. Las nuevas salidas se conservan en su propia carpeta de resultados.

Las clasificaciones de variables y los criterios de compatibilidad geométrica son descripciones explícitas de la representación. Los umbrales de concentración, rareza e IQR son diagnósticos descriptivos. Estos análisis no validan influencia electoral, causalidad, superioridad de una codificación ni el significado político de los clusters.
