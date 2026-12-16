<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2a78d6,50:1baf7a,100:eb6834&height=210&section=header&text=Bayesian%20Youden%20threshold&fontSize=40&fontColor=ffffff&fontAlignY=36&desc=Prevalence-sensitive%20decision%20threshold%20for%20neural%20networks&descSize=16&descAlignY=58&animation=fadeIn" width="100%"/>

<a href="#-the-idea-in-one-animation">
<img src="https://readme-typing-svg.demolab.com?font=Inter&weight=600&size=20&duration=3200&pause=900&color=2A78D6&center=true&vCenter=true&width=760&lines=c*+%3D+argmax+min%7BC_J(c)%2C+B_J(c%3BP)%7D;Expected+false+positives+%3D+expected+false+negatives;No+retraining%3A+only+the+threshold+moves;Python+%2B+PyTorch+%E2%80%A2+R+Shiny+%2B+torch" alt="typing"/>
</a>

<p><b>🌐 English · <a href="README.es.md">Español</a></b></p>

<p>
<a href="https://doi.org/10.5281/zenodo.25304321"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25304321.svg" alt="DOI"/></a>
<img src="https://img.shields.io/badge/Python-3.10%2B-2a78d6?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/PyTorch-CPU-eb6834?style=for-the-badge&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/R-Shiny-1baf7a?style=for-the-badge&logo=r&logoColor=white"/>
<img src="https://img.shields.io/badge/tests-10%2F10-008300?style=for-the-badge&logo=pytest&logoColor=white"/>
<img src="https://img.shields.io/badge/GPU-not%20required-52514e?style=for-the-badge&logo=nvidia&logoColor=white"/>
</p>

</div>

---

##  The idea in one animation

A network with a logistic output delivers a probability, and it is almost always cut at **0.5**.
That threshold ignores the prevalence. The proposed threshold

$$c^{*}=\arg\max_{c}\ \min\{C_J(c),\;B_J(c;P)\}$$

is the point where the **classical** Youden index (the network as an instrument) and the
**Bayesian** one (what the recipient of a prediction learns) cross. It is the unique root of $Q(c)=P$:
**the expected false positives and false negatives are equal**.

<div align="center">
<a href="assets/umbral_prevalencia.png" title="Click to view the static (paused) image and download it">
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/umbral_prevalencia.png"/>
  <img src="assets/umbral_prevalencia.gif" width="85%" alt="c* moves with the prevalence"/>
</picture>
</a>
<br>
<a href="assets/umbral_prevalencia.png"><img src="https://img.shields.io/badge/%E2%8F%B8_View_static-click-52514e?style=flat-square"/></a>
<a href="https://github.com/jf-floresriera/Umbral_desicion_app/raw/main/assets/umbral_prevalencia.png"><img src="https://img.shields.io/badge/%E2%AC%87_PNG-high_resolution-2a78d6?style=flat-square"/></a>
<a href="https://github.com/jf-floresriera/Umbral_desicion_app/raw/main/assets/umbral_prevalencia.svg"><img src="https://img.shields.io/badge/%E2%AC%87_SVG-vector-1baf7a?style=flat-square"/></a>
<a href="https://github.com/jf-floresriera/Umbral_desicion_app/raw/main/assets/umbral_prevalencia.gif"><img src="https://img.shields.io/badge/%E2%AC%87_GIF-animated-eb6834?style=flat-square"/></a>
<br><sub>As the deployment prevalence <i>P</i> changes, the crossing of C<sub>J</sub> and B<sub>J</sub>—and with it c*—moves. The dotted line is the default threshold 0.5.</sub>
</div>

##  Five methods to solve the threshold equation

<div align="center">
<a href="assets/convergencia.png" title="Click to view the static (paused) image and download it">
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/convergencia.png"/>
  <img src="assets/convergencia.gif" width="85%" alt="convergence of the methods"/>
</picture>
</a>
<br>
<a href="assets/convergencia.png"><img src="https://img.shields.io/badge/%E2%8F%B8_View_static-click-52514e?style=flat-square"/></a>
<a href="https://github.com/jf-floresriera/Umbral_desicion_app/raw/main/assets/convergencia.png"><img src="https://img.shields.io/badge/%E2%AC%87_PNG-high_resolution-2a78d6?style=flat-square"/></a>
<a href="https://github.com/jf-floresriera/Umbral_desicion_app/raw/main/assets/convergencia.svg"><img src="https://img.shields.io/badge/%E2%AC%87_SVG-vector-1baf7a?style=flat-square"/></a>
<a href="https://github.com/jf-floresriera/Umbral_desicion_app/raw/main/assets/convergencia.gif"><img src="https://img.shields.io/badge/%E2%AC%87_GIF-animated-eb6834?style=flat-square"/></a>
<br><sub>Error at each evaluation: Newton–Raphson (quadratic) and Brent (robust) are the retained methods.</sub>
</div>

##  Workflow

```mermaid
flowchart LR
    A[🛰️ Drone images<br/>NDVI · EVI · NDRE · GLI] --> C
    B[🌱 Canopy height] --> C
    C[🧠 Perceptron 5-10-5-1<br/>PyTorch / torch] --> D[Output p]
    D --> E{p ≥ c?}
    F[Deployment prevalence P] --> G[Threshold equation<br/>Q c = P]
    G -->|Brent · Newton| E
    E --> H[✅ Healthy / diseased site]
```

## Quick start

<details open>
<summary><b> Python + PyTorch + Shiny</b></summary>

```bash
sudo apt install python3-venv python3-full        # first time only (Ubuntu/Debian)
python3 -m venv .venv
source .venv/bin/activate                          # from here on, pip installs only inside .venv
# CPU-only PyTorch (≈200 MB, no video drivers or graphics card needed)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest -q                       # reproduces Tables 2, 3, 5, and 6 of the article
shiny run --reload app/app.py   # open http://127.0.0.1:8000 in the browser
```
Every time you open a new terminal, activate the environment with `source .venv/bin/activate`.
</details>

<details>
<summary><b> R + Shiny + torch (bslib design)</b></summary>

From the **terminal** (not inside R):
```bash
sudo apt install r-base libcurl4-openssl-dev libssl-dev libxml2-dev   # first time only
Rscript app_r/instalar.R          # only once; torch is installed in its CPU version
Rscript -e 'shiny::runApp("app_r", launch.browser = TRUE)'
```
Or from the R / RStudio console, with the repository as the working directory:
```r
source("app_r/instalar.R")
shiny::runApp("app_r")
```
</details>

<details>
<summary><b>🟩 Do you have an NVIDIA GPU? (optional)</b></summary>

By default everything runs on the **CPU**: the network has 121 parameters and trains in seconds,
so a GPU is not needed (with such small networks it may even be slower).
If you want to use it:

| | Installation | Use |
| --- | --- | --- |
| **Python** | `pip install torch` (CUDA version, several GB) with the NVIDIA drivers installed | In the app: *Device → NVIDIA GPU if available*; in code: `RedTorch(dispositivo="auto")` or `"cuda"` |
| **R** | `torch::install_torch()` on a computer with CUDA | In the app: *Device → GPU*; in code: `entrenar_red(..., dispositivo = "auto")` |

With `"auto"`, the CPU is used without error if there is no GPU.
</details>

##  Contents

| Path | What it does |
| --- | --- |
| `src/umbral/metricas.py` | Se, Sp, PPV, NPV, C<sub>J</sub>, B<sub>J</sub>, B<sub>G</sub>, F<sub>1</sub>, MCC, and Proposition 3 |
| `src/umbral/binormal.py` | Logit-binormal model reconstructed from the confusion matrix |
| `src/umbral/raices.py` | Bisection, Newton–Raphson, secant, Brent, and ITP |
| `src/umbral/umbral.py` | c* from the matrix (model) or from the scores (1 − P quantile) |
| `src/umbral/red_torch.py` | 5-10-5-1 perceptron in PyTorch (Section 4.3 of the article) |
| `src/umbral/validacion.py` | Stratified and **location-grouped** cross-validation |
| `src/umbral/sinteticos.py` | Synthetic data with the structure of the experiment |
| `app/app.py` | Shiny app for Python |
| `app_r/app.R` | Single-file R Shiny app (bslib, plotly, and torch for R) |
| `figures/make_figures.py` | Reproduces Figures 1–6 of the article in English and Spanish (`figures/en`, `figures/es`) |
| `tools/generar_animaciones.py` | Regenerates the GIFs of this README (English in `assets/`, Spanish in `assets/es/`) |

The function and variable names of the package are in Spanish, as in the code of the article
(e.g., `desde_matriz` = *from matrix*, `VP`/`VN` = TP/TN, `VPP`/`VPN` = PPV/NPV); the documentation is in English.

##  The app

Both apps (Python and R) are **bilingual**: choose the language in the top bar
(*English* / *Español*) or add `?lang=en` / `?lang=es` to the address.

| Tab | Content |
| --- | --- |
| **1 · From the matrix** | c*, logit-binormal model, table of the four thresholds, Proposition 3 |
| **2 · Numerical methods** | Comparison of the five methods and their convergence |
| **3 · Data and network** | Trains the network with synthetic data or with your local CSV; stratified vs. grouped CV |
| **4 · Prevalence shift** | c*(P) for several values of κ |

##  Data availability

The code, documentation, and figures are openly available here and archived in Zenodo.
The field data are **not published**: `data/` and all `.csv` files are excluded by
`.gitignore`. They are available from the authors **upon reasonable request**.
The CSV is loaded only in the app running on your computer. See `data/README.md`.
The confusion matrix analyzed in the article (Table 2) is enough to reproduce all of its
figures and tables.

##  How to cite

Use the *Cite this repository* button on GitHub (file `CITATION.cff`) or the Zenodo DOI: [10.5281/zenodo.25304321](https://doi.org/10.5281/zenodo.25304321).
License: [MIT](LICENSE).

##  Author

**Jesús Enrique Flores Riera** · [ORCID 0000-0002-8167-4212](https://orcid.org/0000-0002-8167-4212)
Universidad Nacional de Colombia

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:eb6834,50:1baf7a,100:2a78d6&height=110&section=footer" width="100%"/>
</div>
