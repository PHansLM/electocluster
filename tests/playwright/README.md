# Pruebas de navegador PW01–PW05

Batería automatizada con **Playwright Test y Chromium**. Usa el Python del entorno
del prototipo para preparar datos, iniciar Streamlit y contrastar archivos. Es
independiente de `validate_iteration5.py` y de Streamlit AppTest.

## Instalación

Desde la raíz del repositorio, con el entorno Python del proyecto activado y
sus dependencias instaladas. Se requiere Node.js 20 o posterior, npm y el archivo
LAPOP Bolivia 2023 en formato Stata obtenido por el usuario.

```powershell
npm --prefix tests/playwright ci
npm --prefix tests/playwright exec -- playwright install chromium
python tests/run_playwright.py --check
```

El archivo predeterminado es `data/raw/lapop_bolivia_2023.dta`. Para indicar otra
ruta, agrega `--dataset "D:\datos\BOL_2023_LAPOP_AmericasBarometer_v1.0_w.dta"`.
Estos escenarios esperan la muestra de referencia de 1706 filas y 208 columnas.
La batería no descarga ni distribuye los datos.

## Comandos

```powershell
# Listar casos sin abrir navegador ni calcular resultados.
python tests/run_playwright.py --list

# Ejecutar los cinco casos.
python tests/run_playwright.py

# Ejecutar un caso mostrando el navegador.
python tests/run_playwright.py --case PW03 --headed

# Ampliar el límite por caso si el equipo lo requiere (900 segundos por defecto).
python tests/run_playwright.py --timeout-seconds 1200
```

Ejecuta el lanzador con el mismo Python que usas para el prototipo. No se necesita
iniciar Streamlit previamente. Cada caso levanta y cierra su propio servidor en
un puerto local disponible. No usa el servidor del puerto 8501.

## Escenarios y condiciones de preparación

| Caso | Preparación fuera del navegador | Acción y comprobación principal |
| --- | --- | --- |
| PW01 | Copiar LAPOP y generar un CSV sin `q10inc`, `etid`, `ocupoit` y `q12cn`. | Cargar el CSV desde la interfaz, comprobar 36/40 variables, 90 % de cobertura, advertencia y acceso a Faltantes. Guardar captura de la tabla. No ejecutar el pipeline incompleto. |
| PW02 | Preprocesar LAPOP y guardar una ejecución de WKMedoids mediante las funciones Python del prototipo. | Consultar esa ejecución en Resultados, comprobar 13 grupos y cobertura total. Verificar que la consulta no cambió el dataset, las asignaciones ni el registro de métricas, y que no agregó ejecuciones. |
| PW03 | Copiar solo el archivo crudo, sin dataset procesado ni resultados previos. | Ejecutar desde el navegador el pipeline y los tres algoritmos canónicos. Comprobar dataset 1706 × 28, ausencia de nulos, rango 0–1, tres registros nuevos, asignaciones, métricas finitas y correspondencia del hash. Contrastar los grupos y el ruido de referencia (13/0, 2/0 y 4/1410). Consultar cada ejecución y comprobar sus indicadores en pantalla. |
| PW04 | Preparar el dataset procesado y los pesos por defecto. | Editar un peso sin guardarlo y comprobar que el JSON no cambia. Guardarlo y comprobar el archivo y la permanencia al navegar. Restaurar el peso. Editar k de 13 a 12, comprobar el aviso y la confirmación al salir sin guardar. Guardar la configuración y comprobar su permanencia al cambiar de página dentro de la misma sesión. |
| PW05 | Preparar un dataset procesado y una ejecución propia de WKMedoids. | Descargar el CSV mediante su botón real. Contrastar sus 13 filas, 31 columnas, tamaños, porcentajes y medias de las 28 variables con un cálculo independiente desde el dataset y sus asignaciones. |

PW02 y PW05 usan resultados nuevos creados como precondición. No dependen de
las ejecuciones históricas almacenadas en el equipo. PW03 es el caso que realiza
el flujo completo desde la interfaz. PW04 no comprueba conservación de parámetros
tras reiniciar el servidor. La tabla de columnas ausentes también queda capturada
para revisión visual, sin atribuir al navegador comprobaciones de cada celda del
canvas que no se hayan automatizado.

Estas pruebas comprueban funcionamiento del software. No validan el significado
político de los perfiles ni demuestran superioridad general de un algoritmo.

## Aislamiento y evidencia

Cada invocación crea `output/playwright/<fecha_hora_id>/`. Cada caso tiene una
copia independiente de `src/` y `.streamlit/`, y su propia carpeta de datos y
resultados. Se copian los archivos actuales del código, incluidos los cambios
sin commit. Se restablecen los pesos por defecto **solo en la copia**. No se
copian el entorno virtual, los resultados locales ni el repositorio `.git`.

El manifiesto registra el commit y estado del proyecto original, hashes del
código copiado, del dataset y de los pesos preparados. Las ejecuciones de la
copia no se presentan como si provinieran de un checkout Git limpio. Su identidad
de origen se consulta en `manifest.json`.

En la carpeta de salida se conservan:

- `results.json` y `report/index.html`: resultados e informe de Playwright.
- `PW01/` a `PW05/`: copias, capturas, datos generados, manifiestos y logs.
- `verified_pipeline.json` o `verified_export.json`: contrastes de artefactos en el caso correspondiente.
- `browser/`: capturas y trazas cuando un caso falla.
- `source_before.json` y `source_integrity.json`: hashes iniciales y comparación final del código, configuración, datos y resultados originales.

La ejecución devuelve 0 si los casos seleccionados pasan y no cambió el original,
1 ante un fallo, y 2 si faltan requisitos. Si falla la preparación de un caso,
consulta su `preparation.log`. Una interrupción forzada del proceso puede impedir
el cierre normal del servidor. No ejecutes otras tareas que modifiquen los datos,
configuración o resultados originales mientras corre la batería, porque el control
de integridad detectará esos cambios externos.

Las carpetas de salida y `node_modules/` están excluidas de Git. Las copias y los
CSV contienen datos locales y no deben publicarse. Lo versionable es el código,
el archivo de dependencias, su lockfile y estas instrucciones. Los casos guiados
ejecutados anteriormente mediante Playwright CLI conservan su evidencia propia.
Crear esta batería no convierte retroactivamente esas corridas en ejecuciones de
Playwright Test.
