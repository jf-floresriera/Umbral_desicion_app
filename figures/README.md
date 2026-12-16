# Figures of the article · Figuras del artículo

**English** · [Español](#español)

`make_figures.py` reproduces Figures 1–6 of the article from the confusion matrix at
c₀ = 0.5 (TP = 9, FN = 18, FP = 10, TN = 175), using the package in `src/umbral`.
The field data are not needed.

```bash
python figures/make_figures.py            # English and Spanish
python figures/make_figures.py --lang en  # English only
```

| Folder | Content |
| --- | --- |
| `en/` | `figure_1` … `figure_6` in English (decimal point), PNG 300 dpi and vector PDF |
| `es/` | `figura_1` … `figura_6` in Spanish (decimal comma), PNG 300 dpi and vector PDF |

| Figure | Content |
| --- | --- |
| 1 | Workflow: drone images and field sampling → perceptron → threshold equation |
| 2 | Metrics of the fixed network as functions of the prevalence (Proposition 3) |
| 3 | Logit-binormal model of the preactivation and the three thresholds |
| 4 | C<sub>J</sub>, B<sub>J</sub>, and the objective function F as functions of the threshold |
| 5 | Error of the five numerical methods at each evaluation of g |
| 6 | Proposed threshold c*(P) for four values of κ |

---

## Español

`make_figures.py` reproduce las figuras 1 a 6 del artículo a partir de la matriz de confusión
en c₀ = 0,5 (VP = 9, FN = 18, FP = 10, VN = 175), con el paquete de `src/umbral`.
No se necesitan los datos de campo.

```bash
python figures/make_figures.py            # inglés y español
python figures/make_figures.py --lang es  # solo español
```

`en/` contiene las figuras en inglés (punto decimal) y `es/` en español (coma decimal),
en PNG de 300 dpi y PDF vectorial.
