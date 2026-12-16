# Data folder (local) · Carpeta de datos (local)

**English** · [Español](#español)

The field data are **not published** in this repository: everything placed here,
except this file, is excluded by `.gitignore`.

Put your file (for example `healthy_diseased.csv`) in this folder or load it
from tab 3 of the app. The CSV must have, per row (site–campaign observation):

| Suggested column | Content |
| --- | --- |
| clase | original severity 0–5 or the binary class |
| ubicacion | location identifier (for grouped cross-validation) |
| campana or dds | campaign or days after planting |
| NDVI, EVI, NDRE, GLI, altura | the five predictors (`altura` = plant height) |

In the app you choose which value of the class counts as positive (diseased); this way
the coding can be checked without modifying the file.

---

## Español

Los datos de campo **no se publican** en este repositorio: todo lo que se ponga aquí,
salvo este archivo, está excluido por `.gitignore`.

Coloca tu archivo (por ejemplo `healthy_diseased.csv`) en esta carpeta o cárgalo
desde la pestaña 3 de la app. El CSV debe tener, por fila (observación sitio-campaña):

| Columna sugerida | Contenido |
| --- | --- |
| clase | severidad original 0–5 o la clase binaria |
| ubicacion | identificador de la ubicación (para la validación cruzada agrupada) |
| campana o dds | campaña o días después de la siembra |
| NDVI, EVI, NDRE, GLI, altura | los cinco predictores |

En la app se elige qué valor de la clase cuenta como positivo (enfermo); así se
puede verificar la codificación sin modificar el archivo.
