"""Reproduce Figures 1–6 of the article in English and Spanish.
Reproduce las figuras 1 a 6 del artículo en inglés y en español.

    python figures/make_figures.py              # both languages / ambos idiomas
    python figures/make_figures.py --lang en    # one language / un idioma

Output / salida: figures/en/figure_N.png (300 dpi) and .pdf (vector); figures/es/figura_N.*
Only the confusion matrix at c0 = 0.5 is needed (TP=9, FN=18, FP=10, TN=175);
the field data are not required.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy.optimize import brentq
from scipy.stats import norm

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from umbral import metricas as M, raices, umbral  # noqa: E402
from umbral.binormal import ModeloBinormal, logit  # noqa: E402

VP, FN, FP, VN = 9, 18, 10, 175
P_OBS = (VP + FN) / (VP + FN + FP + VN)
MOD = ModeloBinormal.desde_conteos(VP, FN, FP, VN)
SE0, SP0 = VP / (VP + FN), VN / (VN + FP)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavusans",
    "font.size": 9, "legend.fontsize": 7, "axes.linewidth": 0.8,
})
BLUE, RED, GREEN, PURPLE, ORANGE, SALMON = "#0046ad", "#d7191c", "#00873e", "#5e3c99", "#e66101", "#f4a582"

TXT = {
    "en": {
        "dir": "en", "name": "figure", "dec": ".",
        "f1_img": "Multispectral\nimages (drone)\nNDVI, EVI, NDRE, GLI\n(median per site)",
        "f1_field": "Field sampling\nplant height\nseverity 0–5\n(1 m × 1 m site)",
        "f1_std": "standard-\nization", "f1_mlp": "multilayer perceptron (10, 5)",
        "f1_layers": ["input\n5", "hidden 1\n10, ", "hidden 2\n5, ", "output\n1, "],
        "f1_rule": "rule", "f1_cm": "confusion matrix at", "f1_metrics": "→ Se, Sp, PPV, NPV",
        "f1_eq": "threshold equation",
        "f2_bj": "(Bayesian Youden)", "f2_cj": "(classical Youden)", "f2_ca": "(accuracy)",
        "f2_bg": "(geometric)", "f2_x": "Prevalence", "f2_y": "Metric value",
        "f3_h": "healthy sites", "f3_d": "diseased sites",
        "f3_x": "(preactivation of the output unit)", "f3_y": "Density",
        "f4_x": "Threshold $c$ on the network output $p$", "f4_y": "Index value",
        "f5_m": {"Bisección": "Bisection", "Secante": "Secant"}, "f5_x": "Evaluations of $g$",
        "f5_y": "$|c - c^*|$ at the evaluated point", "f5_eps": "machine epsilon",
        "f6_x": "Deployment prevalence $P$", "f6_y": "Threshold $c^*(P)$",
    },
    "es": {
        "dir": "es", "name": "figura", "dec": ",",
        "f1_img": "Imágenes\nmultiespectrales (dron)\nNDVI, EVI, NDRE, GLI\n(mediana por sitio)",
        "f1_field": "Muestreo de campo\naltura de planta\nseveridad 0–5\n(sitio 1 m × 1 m)",
        "f1_std": "estandari-\nzación", "f1_mlp": "perceptrón multicapa (10, 5)",
        "f1_layers": ["entrada\n5", "oculta 1\n10, ", "oculta 2\n5, ", "salida\n1, "],
        "f1_rule": "regla", "f1_cm": "matriz de confusión en", "f1_metrics": "→ Se, Sp, VPP, VPN",
        "f1_eq": "ecuación del umbral",
        "f2_bj": "(Youden bayesiano)", "f2_cj": "(Youden clásico)", "f2_ca": "(exactitud)",
        "f2_bg": "(geométrica)", "f2_x": "Prevalencia", "f2_y": "Valor de la métrica",
        "f3_h": "sitios sanos", "f3_d": "sitios enfermos",
        "f3_x": "(preactivación de la unidad de salida)", "f3_y": "Densidad",
        "f4_x": "Umbral $c$ sobre la salida $p$ de la red", "f4_y": "Valor del índice",
        "f5_m": {}, "f5_x": "Evaluaciones de $g$",
        "f5_y": "$|c - c^*|$ en el punto evaluado", "f5_eps": "épsilon de máquina",
        "f6_x": "Prevalencia $P$ de uso", "f6_y": "Umbral $c^*(P)$",
    },
}


def num(x, t, fmt="{:.3f}"):
    """Format a number with the decimal mark of the language."""
    return fmt.format(x).replace(".", t["dec"])


# ------------------------------------------------------------------- Figure 1
def _box(ax, x, y, w, h, text, fc, fs):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=fc, ec="black", lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color="black", mutation_scale=12))


def figura1(t):
    fig = plt.figure(figsize=(6.82, 2.61))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 2045); ax.set_ylim(784, 0); ax.axis("off")
    fs = 8.6
    _box(ax, 62, 82, 370, 238, t["f1_img"], "#cfe2f3", 7.4)
    _box(ax, 62, 412, 370, 238, t["f1_field"], "#d9ead3", 7.4)
    _box(ax, 500, 308, 184, 148, t["f1_std"] + "\n" + r"$\mathbf{x} \in \mathbb{R}^5$", "#fff2cc", fs)
    _arrow(ax, 437, 205, 500, 325); _arrow(ax, 437, 525, 500, 437)
    capas = [(758, 5, BLUE), (904, 10, PURPLE), (1050, 5, PURPLE), (1188, 1, RED)]
    ys = {x: 381 + (np.arange(n) - (n - 1) / 2) * 57.2 for x, n, _ in capas}
    for (xa, _, _), (xb, _, _) in zip(capas, capas[1:]):
        for ya in ys[xa]:
            for yb in ys[xb]:
                ax.plot([xa, xb], [ya, yb], color="#aaaaaa", lw=0.6, zorder=1)
    for x, n, col in capas:
        ax.scatter([x] * n, ys[x], s=150, color=col, edgecolor="black", lw=0.9, zorder=3)
    ax.text(968, 62, t["f1_mlp"], ha="center", va="center", fontsize=10, fontweight="bold")
    simbolos = ["", r"$\varphi$", r"$\varphi$", r"$\sigma$"]
    for (x, _, _), lab, s in zip(capas, t["f1_layers"], simbolos):
        ax.text(x, 707, lab + s, ha="center", va="center", fontsize=7.6, linespacing=1.3)
    _arrow(ax, 690, 381, 728, 381); _arrow(ax, 1215, 381, 1300, 381)
    _box(ax, 1303, 308, 216, 148, r"$p = \sigma(\eta)$" + f"\n{t['f1_rule']} " + r"$p \geq c$", "#fce5cd", fs)
    _box(ax, 1578, 82, 412, 253, f"{t['f1_cm']} " + r"$c$" + f"\n{t['f1_metrics']}\n"
         + r"$C_J,\, B_J(P),\, C_A,\, B_G$", "#f4cccc", fs)
    _box(ax, 1578, 398, 412, 253, f"{t['f1_eq']}\n" + r"$Q(c) = P$" + "\n(Newton–Raphson,\nBrent) "
         + r"$\rightarrow c^*$", "#ead1dc", fs)
    _arrow(ax, 1524, 345, 1580, 270); _arrow(ax, 1783, 343, 1783, 390)
    return fig


# ------------------------------------------------------------------- Figure 2
def figura2(t):
    Ps = np.linspace(0.001, 0.999, 2000)
    m = [M.desde_tasas(SE0, SP0, p) for p in Ps]
    cj = SE0 + SP0 - 1
    eq = M.prevalencias_equilibrio(SE0, SP0)
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.plot(Ps, [x.BJ for x in m], color=RED, lw=2.2, label=r"$B_J(P)$ " + t["f2_bj"])
    ax.axhline(cj, color=BLUE, lw=2.2, ls=(0, (4, 2)), label=r"$C_J$ " + t["f2_cj"])
    ax.plot(Ps, [x.CA for x in m], color=GREEN, lw=1.6, label=r"$C_A(P)$ " + t["f2_ca"])
    ax.plot(Ps, [x.BG for x in m], color=PURPLE, lw=2.2, ls="-.", label=r"$B_G(P)$ " + t["f2_bg"])
    for p in (eq["P1"], eq["P2"]):
        ax.plot([p], [cj], "s", color="black", ms=8, zorder=5)
        ax.annotate(num(p, t), (p, cj), xytext=(2, -14), textcoords="offset points", fontsize=9)
    ax.axvline(P_OBS, color="black", ls=":", lw=1)
    ax.text(P_OBS + 0.01, 0.94, f"$P = {num(P_OBS, t)}$".replace(",", "{,}"), fontsize=9, va="center")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=t["f2_x"] + r" $P$", ylabel=t["f2_y"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------- Figure 3
def figura3(t):
    eta = np.linspace(-6, 3.5, 600)
    s1 = MOD.kappa * MOD.tau
    c_star = umbral.desde_matriz(VP, FN, FP, VN)["c_star"]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.plot(eta, norm.pdf(eta, MOD.m0, MOD.tau), color=BLUE, lw=2, label=t["f3_h"])
    ax.plot(eta, norm.pdf(eta, MOD.m1, s1), color=RED, lw=2, label=t["f3_d"])
    e_cj, e_st = float(logit(MOD.c_youden_clasico())), float(logit(c_star))
    ax.axvline(e_cj, color=GREEN, ls=":", lw=2)
    ax.axvline(e_st, color=ORANGE, lw=2)
    ax.axvline(0, color="black", ls="--", lw=2)
    top = 0.38
    ax.text(e_cj - 0.08, top * 0.96, r"$c_{C_J}$", color=GREEN, ha="right", va="center", fontsize=9)
    ax.text(e_st - 0.08, top * 0.96, r"$c^*$", color=ORANGE, ha="right", va="center", fontsize=9)
    ax.text(0.08, top * 0.96, f"$c_0 = 0{t['dec']}5$".replace(",", "{,}"), ha="left", va="center", fontsize=9)
    ax.set(ylim=(0, top), xlabel=r"$\eta = \mathrm{logit}\,p$ " + t["f3_x"], ylabel=t["f3_y"])
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), frameon=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------- Figure 4
def figura4(t):
    cv = umbral.curvas_modelo(MOD, P_OBS)
    sel = (cv["c"] >= 0.02) & (cv["c"] <= 0.98)
    c, CJ, BJ, F = (cv[k][sel] for k in ("c", "CJ", "BJ", "F"))
    c_star = umbral.desde_matriz(VP, FN, FP, VN)["c_star"]
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.plot(c, F, color=SALMON, lw=7, solid_capstyle="round", label=r"$F(c) = \min\,\{C_J, B_J\}$")
    ax.plot(c, CJ, color=BLUE, lw=2, label=r"$C_J(c)$")
    ax.plot(c, BJ, color=RED, lw=2, label=r"$B_J(c; P)$")
    ax.axhline(1 - P_OBS, color="gray", ls=":", lw=1)
    ax.text(0.03, 1 - P_OBS + 0.01, r"$1 - P$", fontsize=9, va="bottom")
    ax.axvline(c_star, color=ORANGE, ls="--", lw=1.6)
    ax.axvline(0.5, color="black", ls="--", lw=1.6)
    ax.text(c_star + 0.01, 0.02, r"$c^*$", color=ORANGE, fontsize=10, va="bottom")
    ax.text(0.51, 0.02, r"$c_0$", fontsize=10, va="bottom")
    ax.set(xlim=(0, 1), ylim=(0, 0.95), xlabel=t["f4_x"], ylabel=t["f4_y"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------- Figure 5
def figura5(t):
    g, dg = (lambda c: MOD.g(c, P_OBS)), (lambda c: MOD.dg(c, P_OBS))
    ref = brentq(g, 0.01, 0.99, xtol=1e-15)
    floor = np.finfo(float).eps / 2
    corridas = [(raices.biseccion(g, .01, .99), BLUE, "o"), (raices.newton(g, dg, .5), RED, "s"),
                (raices.secante(g, .5, .45), GREEN, "^"), (raices.brent(g, .01, .99), PURPLE, "D"),
                (raices.itp(g, .01, .99), ORANGE, "v")]
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for r, col, mk in corridas:
        err = np.maximum(np.abs(np.array(r["puntos"]) - ref), floor)[:40]
        ax.semilogy(np.arange(1, len(err) + 1), err, color=col, marker=mk, ms=4, lw=1.4,
                    label=t["f5_m"].get(r["metodo"], r["metodo"]))
    ax.axhline(floor, color="gray", ls="--", lw=0.8)
    ax.text(40, floor * 3, t["f5_eps"], fontsize=7, ha="right", va="bottom")
    ax.set(xlim=(0, 41), ylim=(1e-17, 1e5), xlabel=t["f5_x"], ylabel=t["f5_y"])
    ax.set_yticks([1e-17, 1e-14, 1e-11, 1e-8, 1e-5, 1e-2, 1e1, 1e4])
    ax.legend(loc="upper right", ncol=2, frameon=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------- Figure 6
def figura6(t):
    Ps = np.linspace(0.01, 0.5, 200)
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for k, col, lw in ((0.75, PURPLE, 1.8), (1.0, RED, 2.6), (1.25, GREEN, 1.8), (1.5, BLUE, 1.8)):
        cs = [umbral.desde_matriz(VP, FN, FP, VN, P=p, kappa=k)["c_star"] for p in Ps]
        etiqueta = num(k, t, "{:.2f}").rstrip("0") if k != 1 else f"1{t['dec']}0"
        ax.plot(Ps, cs, color=col, lw=lw, label=rf"$\kappa = {etiqueta.replace(',', '{,}')}$")
    ax.axhline(0.5, color="black", ls="--", lw=1.2)
    ax.axvline(P_OBS, color="black", ls=":", lw=1.2)
    ax.set(xlim=(0, 0.5), xlabel=t["f6_x"], ylabel=t["f6_y"])
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def main():
    idiomas = [sys.argv[sys.argv.index("--lang") + 1]] if "--lang" in sys.argv else list(TXT)
    for lang in idiomas:
        t = TXT[lang]
        if t["dec"] == ",":
            plt.rcParams["axes.formatter.use_locale"] = False
        salida = Path(__file__).resolve().parent / t["dir"]
        salida.mkdir(exist_ok=True)
        for n, f in enumerate((figura1, figura2, figura3, figura4, figura5, figura6), start=1):
            fig = f(t)
            if t["dec"] == "," and n in (2, 3, 4, 5, 6):
                for eje in (fig.axes[0].xaxis, fig.axes[0].yaxis):
                    if n == 5 and eje is fig.axes[0].yaxis:
                        continue
                    eje.set_major_formatter(matplotlib.ticker.FuncFormatter(
                        lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))
            for ext in ("png", "pdf"):
                fig.savefig(salida / f"{t['name']}_{n}.{ext}", dpi=300, facecolor="white")
            plt.close(fig)
        print("Figures / figuras:", salida)


if __name__ == "__main__":
    main()
