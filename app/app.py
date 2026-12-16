"""Shiny (Python) app to evaluate the proposed threshold c* with PyTorch.
App Shiny (Python) para evaluar el umbral propuesto c* con PyTorch.

Bilingual interface (English / Español): choose the language in the navigation bar
or open the app with ?lang=en or ?lang=es.

Run from the repository root / Ejecutar desde la raíz del repositorio:
    shiny run --reload app/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shiny import App, reactive, render, ui

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from umbral import metricas as M, raices, sinteticos, umbral, validacion  # noqa: E402
from umbral.binormal import ModeloBinormal  # noqa: E402,F401

COLUMNAS_TABLA = ["c", "VP", "FN", "FP", "VN", "Q", "Se", "Sp", "VPP", "VPN",
                  "CJ", "BJ", "F", "MCC", "CA", "BG", "F1"]

# ------------------------------------------------------------------ translations
IDIOMAS = {"en": "English", "es": "Español"}
IDIOMA_DEFECTO = "en"

TXT = {
    "en": {
        "title": "Bayesian Youden threshold",
        "tab1": "1 · From the confusion matrix",
        "tab2": "2 · Numerical methods",
        "tab3": "3 · Data and network (PyTorch)",
        "tab4": "4 · Prevalence shift",
        "matrix_at": "Matrix at c₀ = 0.5",
        "use_emp": "Use the empirical prevalence",
        "p_use": "Deployment prevalence P",
        "kappa": "κ (ratio of standard deviations)",
        "metrics4": "Metrics at the four thresholds (Table 2)",
        "prop3": "Equilibrium and optimal prevalences (Proposition 3)",
        "tab2_note": "Equation (3.10) is solved with the matrix and prevalence of tab 1.",
        "data": "Data", "synthetic": "Synthetic", "my_csv": "My CSV",
        "csv": "CSV (not stored)", "col_y": "Class column",
        "val_pos": "Value of the positive (diseased) class", "col_x": "Predictors",
        "col_g": "Location column (for grouped CV)",
        "sint_prev": "Synthetic prevalence", "sint_sep": "Class separation",
        "cv": "Cross-validation (5 folds)", "strat": "Stratified", "group": "Grouped by location",
        "both": "Compare both", "epochs": "Maximum epochs",
        "weight": "Weight positives in the loss (pos_weight)", "device": "Device",
        "gpu": "NVIDIA GPU if available", "train": "Train and evaluate",
        "tab4_note": "c*(P) for the matrix of tab 1 and the four values of κ (Figure 6 and Table 6).",
        "model": "Model", "obj_title": "Objective function (logit-binormal model)",
        "thr_axis": "threshold c", "idx_axis": "index", "eval_axis": "evaluation of g",
        "prev_axis": "deployment prevalence P", "none": "(none)",
        "need_csv": "Load the CSV and choose the class and the predictors.",
        "training": "Training network (CV {})…", "matrix_05": "matrix at 0.5",
        "emp_cstar": "empirical c* (1−P quantile)", "positives": "positives", "prevalence": "prevalence",
        "emp_curves": "Empirical curves (CV {})", "threshold": "Threshold",
        "scheme": {"Estratificada": "stratified", "Agrupada": "grouped"},
        "rows": {"c0 (red)": "c0 (network)", "c* (propuesto)": "c* (proposed)",
                 "c_CJ (Youden clásico)": "c_CJ (classical Youden)", "c_VPP=0,5": "c_PPV=0.5",
                 "c0 (0,5)": "c0 (0.5)", "c* (cuantil 1-P)": "c* (1−P quantile)",
                 "argmax F (malla)": "argmax F (grid)"},
        "cols": {"VP": "TP", "VN": "TN", "VPP": "PPV", "VPN": "NPV", "Método": "Method", "Raíz": "Root",
                 "Eval. hasta 1e-12": "Eval. to 1e-12", "Tiempo (µs)": "Time (µs)",
                 "Convergió": "Converged"},
        "methods": {"Bisección": "Bisection", "Secante": "Secant"},
        "dec": ".",
    },
    "es": {
        "title": "Umbral de Youden bayesiano",
        "tab1": "1 · Desde la matriz de confusión",
        "tab2": "2 · Métodos numéricos",
        "tab3": "3 · Datos y red (PyTorch)",
        "tab4": "4 · Cambio de prevalencia",
        "matrix_at": "Matriz en c₀ = 0,5",
        "use_emp": "Usar la prevalencia empírica",
        "p_use": "Prevalencia de uso P",
        "kappa": "κ (cociente de desviaciones)",
        "metrics4": "Métricas en los cuatro umbrales (tabla 2)",
        "prop3": "Prevalencias de equilibrio y óptima (proposición 3)",
        "tab2_note": "Se resuelve la ecuación (3.10) con la matriz y la prevalencia de la pestaña 1.",
        "data": "Datos", "synthetic": "Sintéticos", "my_csv": "Mi CSV",
        "csv": "CSV (no se guarda)", "col_y": "Columna de la clase",
        "val_pos": "Valor de la clase positiva (enfermo)", "col_x": "Predictores",
        "col_g": "Columna de ubicación (para CV agrupada)",
        "sint_prev": "Prevalencia sintética", "sint_sep": "Separación entre clases",
        "cv": "Validación cruzada (5 particiones)", "strat": "Estratificada", "group": "Agrupada por ubicación",
        "both": "Comparar ambas", "epochs": "Épocas máximas",
        "weight": "Ponderar positivos en la pérdida (pos_weight)", "device": "Dispositivo",
        "gpu": "GPU NVIDIA si está disponible", "train": "Entrenar y evaluar",
        "tab4_note": "c*(P) para la matriz de la pestaña 1 y los cuatro valores de κ (figura 6 y tabla 6).",
        "model": "Modelo", "obj_title": "Función objetivo (modelo logit-binormal)",
        "thr_axis": "umbral c", "idx_axis": "índice", "eval_axis": "evaluación de g",
        "prev_axis": "prevalencia de uso P", "none": "(ninguna)",
        "need_csv": "Carga el CSV y elige la clase y los predictores.",
        "training": "Entrenando red (CV {})…", "matrix_05": "matriz en 0,5",
        "emp_cstar": "c* empírico (cuantil 1−P)", "positives": "positivos", "prevalence": "prevalencia",
        "emp_curves": "Curvas empíricas (CV {})", "threshold": "Umbral",
        "scheme": {"Estratificada": "estratificada", "Agrupada": "agrupada"},
        "rows": {}, "cols": {}, "methods": {},
        "dec": ",",
    },
}


def _idioma(valor) -> str:
    return valor if valor in TXT else IDIOMA_DEFECTO


def _tabla(d: dict, lang: str) -> pd.DataFrame:
    t = TXT[lang]
    df = pd.DataFrame(d).T
    cols = [c for c in COLUMNAS_TABLA if c in df.columns]
    df = df[cols].astype(float).round(4)
    df.index = [_fila(k, lang) for k in df.index]
    return df.rename(columns=t["cols"]).reset_index(names=t["threshold"])


def _fila(nombre: str, lang: str) -> str:
    """Translate row labels, including 'Scheme · label' rows of tab 3."""
    t = TXT[lang]
    if " · " in nombre:
        esquema, resto = nombre.split(" · ", 1)
        return f"{t['scheme'].get(esquema, esquema).capitalize()} · {t['rows'].get(resto, resto)}"
    return t["rows"].get(nombre, nombre)


def _grafico_curvas(curvas, marcas: dict, titulo: str, lang: str):
    t = TXT[lang]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(curvas["c"], curvas["CJ"], label="$C_J(c)$")
    ax.plot(curvas["c"], curvas["BJ"], label="$B_J(c;P)$")
    ax.plot(curvas["c"], curvas["F"], lw=4, alpha=0.35, label="$F=\\min\\{C_J,B_J\\}$")
    for nombre, c in marcas.items():
        ax.axvline(c, ls="--", lw=1, color="gray")
        ax.text(c, ax.get_ylim()[1] * 0.95, nombre, rotation=90, va="top", fontsize=8)
    ax.set_xlabel(t["thr_axis"]); ax.set_ylabel(t["idx_axis"]); ax.set_title(titulo)
    ax.set_xlim(0, 1); ax.legend(loc="lower right"); fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- UI
def _selector_idioma(lang: str):
    """Language selector; changing it reloads the page with ?lang=xx."""
    script = ui.tags.script(
        "$(document).on('shiny:inputchanged', function (e) {"
        f"  if (e.name === 'lang' && e.value !== '{lang}') {{"
        "    var u = new URL(window.location.href); u.searchParams.set('lang', e.value);"
        "    window.location.href = u.toString(); } });")
    return ui.nav_control(ui.div(ui.input_select("lang", None, IDIOMAS, selected=lang, width="130px"),
                                 script, style="margin-top: 0.4rem;"))


def app_ui(request):
    lang = _idioma(request.query_params.get("lang", IDIOMA_DEFECTO))
    t = TXT[lang]

    pestaña_matriz = ui.nav_panel(
        t["tab1"],
        ui.layout_sidebar(
            ui.sidebar(
                ui.h5(t["matrix_at"]),
                ui.input_numeric("vp", "TP" if lang == "en" else "VP", 9, min=0),
                ui.input_numeric("fn", "FN", 18, min=0),
                ui.input_numeric("fp", "FP", 10, min=0),
                ui.input_numeric("vn", "TN" if lang == "en" else "VN", 175, min=0),
                ui.input_checkbox("p_emp", t["use_emp"], True),
                ui.panel_conditional("!input.p_emp",
                                     ui.input_slider("p_uso", t["p_use"], 0.01, 0.5, 0.127, step=0.001)),
                ui.input_select("kappa", t["kappa"], ["0.75", "1", "1.25", "1.5"], selected="1"),
                width=300,
            ),
            ui.output_text_verbatim("res_umbral"),
            ui.output_plot("graf_matriz", height="380px"),
            ui.h5(t["metrics4"]),
            ui.output_data_frame("tabla_matriz"),
            ui.h5(t["prop3"]),
            ui.output_data_frame("tabla_prop3"),
        ),
    )

    pestaña_metodos = ui.nav_panel(
        t["tab2"],
        ui.p(t["tab2_note"]),
        ui.output_data_frame("tabla_metodos"),
        ui.output_plot("graf_metodos", height="380px"),
    )

    pestaña_red = ui.nav_panel(
        t["tab3"],
        ui.layout_sidebar(
            ui.sidebar(
                ui.input_radio_buttons("fuente", t["data"], {"sint": t["synthetic"], "csv": t["my_csv"]},
                                       selected="sint"),
                ui.panel_conditional("input.fuente === 'csv'",
                                     ui.input_file("archivo", t["csv"], accept=[".csv"]),
                                     ui.input_select("col_y", t["col_y"], []),
                                     ui.input_select("val_pos", t["val_pos"], []),
                                     ui.input_selectize("col_x", t["col_x"], [], multiple=True),
                                     ui.input_select("col_g", t["col_g"], [])),
                ui.panel_conditional("input.fuente === 'sint'",
                                     ui.input_slider("sint_prev", t["sint_prev"], 0.05, 0.5, 0.13, step=0.01),
                                     ui.input_slider("sint_sep", t["sint_sep"], 0.2, 3.0, 1.2, step=0.1)),
                ui.input_radio_buttons("tipo_cv", t["cv"],
                                       {"estr": t["strat"], "agr": t["group"], "ambas": t["both"]},
                                       selected="ambas"),
                ui.input_numeric("epocas", t["epochs"], 500, min=10, max=5000),
                ui.input_checkbox("pesar", t["weight"], False),
                ui.input_select("disp", t["device"], {"cpu": "CPU", "auto": t["gpu"]}, selected="cpu"),
                ui.input_action_button("entrenar", t["train"], class_="btn-primary"),
                width=320,
            ),
            ui.output_text_verbatim("res_red"),
            ui.output_data_frame("tabla_red"),
            ui.output_plot("graf_red", height="380px"),
        ),
    )

    pestaña_prev = ui.nav_panel(
        t["tab4"],
        ui.p(t["tab4_note"]),
        ui.output_plot("graf_prev", height="380px"),
        ui.output_data_frame("tabla_prev"),
    )

    return ui.page_navbar(pestaña_matriz, pestaña_metodos, pestaña_red, pestaña_prev,
                          ui.nav_spacer(), _selector_idioma(lang),
                          title=t["title"], lang=lang)


# ----------------------------------------------------------------------- server
def server(input, output, session):

    def lang() -> str:
        return _idioma(input.lang())

    def T(clave: str):
        return TXT[lang()][clave]

    @reactive.calc
    def resultado_matriz():
        P = None if input.p_emp() else input.p_uso()
        return umbral.desde_matriz(input.vp(), input.fn(), input.fp(), input.vn(),
                                   P=P, kappa=float(input.kappa()))

    @render.text
    def res_umbral():
        r = resultado_matriz(); mod = r["modelo"]
        return (f"P = {r['P']:.4f}   c* = {r['c_star']:.10f}   logit c* = {np.log(r['c_star']/(1-r['c_star'])):.3f}\n"
                f"{T('model')}: m0 = {mod.m0:.3f}, m1 = {mod.m1:.3f}, τ = d' = {mod.tau:.3f}, AUC = {mod.auc():.3f}")

    @render.plot
    def graf_matriz():
        r = resultado_matriz()
        curvas = umbral.curvas_modelo(r["modelo"], r["P"])
        marcas = {k.split(" ")[0]: v["c"] for k, v in r["tabla"].items()}
        if lang() == "en":
            marcas = {k.replace("VPP", "PPV").replace("0,5", "0.5"): v for k, v in marcas.items()}
        return _grafico_curvas(curvas, marcas, T("obj_title"), lang())

    @render.data_frame
    def tabla_matriz():
        return _tabla(resultado_matriz()["tabla"], lang())

    @render.data_frame
    def tabla_prop3():
        n1, n0 = input.vp() + input.fn(), input.fp() + input.vn()
        d = M.prevalencias_equilibrio(input.vp() / n1, input.vn() / n0)
        return pd.DataFrame([{k: round(v, 4) for k, v in d.items()}])

    # --- numerical methods / métodos numéricos ---
    @reactive.calc
    def comparacion():
        r = resultado_matriz(); mod, P = r["modelo"], r["P"]
        return raices.comparar(lambda c: mod.g(c, P), lambda c: mod.dg(c, P), r["c_star"])

    def _metodo(nombre: str) -> str:
        return T("methods").get(nombre, nombre)

    @render.data_frame
    def tabla_metodos():
        df = pd.DataFrame([{k: v for k, v in f.items() if k != "Errores"} for f in comparacion()])
        df["Método"] = df["Método"].map(_metodo)
        return df.rename(columns=T("cols"))

    @render.plot
    def graf_metodos():
        fig, ax = plt.subplots(figsize=(7, 4))
        for f in comparacion():
            e = np.maximum(np.array(f["Errores"]), 1e-16)
            ax.semilogy(np.arange(1, len(e) + 1), e, marker="o", ms=3, label=_metodo(f["Método"]))
        ax.set_xlabel(T("eval_axis")); ax.set_ylabel("|c(k) − c*|"); ax.legend(); fig.tight_layout()
        return fig

    # --- data and network / datos y red ---
    @reactive.calc
    def datos_csv():
        f = input.archivo()
        return None if not f else pd.read_csv(f[0]["datapath"])

    @reactive.effect
    def _actualizar_columnas():
        df = datos_csv()
        if df is None:
            return
        cols = list(df.columns)
        ui.update_select("col_y", choices=cols)
        ui.update_selectize("col_x", choices=cols)
        ui.update_select("col_g", choices=[T("none")] + cols)

    @reactive.effect
    def _actualizar_valores():
        df = datos_csv()
        if df is None or not input.col_y():
            return
        ui.update_select("val_pos", choices=[str(v) for v in sorted(df[input.col_y()].dropna().unique())])

    @reactive.calc
    @reactive.event(input.entrenar)
    def entrenamiento():
        from umbral.red_torch import RedTorch
        if input.fuente() == "sint":
            df = sinteticos.generar(prevalencia=input.sint_prev(), separacion=input.sint_sep())
            X, y, grupos = df[sinteticos.PREDICTORES].to_numpy(), df["enfermo"].to_numpy(), df["ubicacion"].to_numpy()
        else:
            df = datos_csv()
            if df is None or not input.col_x():
                raise ValueError(T("need_csv"))
            d = df.dropna(subset=list(input.col_x()) + [input.col_y()])
            X = d[list(input.col_x())].to_numpy(dtype=float)
            y = (d[input.col_y()].astype(str) == input.val_pos()).astype(int).to_numpy()
            grupos = None if input.col_g() in ("", TXT["en"]["none"], TXT["es"]["none"]) else d[input.col_g()].to_numpy()
        P = y.mean()
        pw = (1 - P) / P if input.pesar() else None
        fabrica = lambda s: RedTorch(epocas=input.epocas(), semilla=s, peso_positivos=pw,
                                     dispositivo=input.disp())
        esquemas = {"estr": ["Estratificada"], "agr": ["Agrupada"], "ambas": ["Estratificada", "Agrupada"]}[input.tipo_cv()]
        if "Agrupada" in esquemas and grupos is None:
            esquemas = ["Estratificada"]
        salida = {}
        with ui.Progress(min=0, max=len(esquemas)) as prog:
            for i, nombre in enumerate(esquemas):
                prog.set(i, message=T("training").format(T("scheme")[nombre]))
                p = validacion.predicciones_cv(fabrica, X, y, grupos if nombre == "Agrupada" else None)
                salida[nombre] = {"p": p, "emp": umbral.desde_puntajes(y, p)}
        return {"y": y, "n": len(y), "P": P, "esquemas": salida}

    @render.text
    def res_red():
        r = entrenamiento()
        en = lang() == "en"
        lineas = [f"n = {r['n']}, {T('positives')} = {int(r['y'].sum())}, {T('prevalence')} = {r['P']:.3f}"]
        for nombre, s in r["esquemas"].items():
            k = validacion.matriz(r["y"], s["p"])
            tp, tn = ("TP", "TN") if en else ("VP", "VN")
            lineas.append(f"[{T('scheme')[nombre].capitalize()}] {T('matrix_05')}: "
                          f"{tp}={k['VP']} FN={k['FN']} FP={k['FP']} {tn}={k['VN']}   "
                          f"{T('emp_cstar')} = {s['emp']['c_star']:.4f}")
        return "\n".join(lineas)

    @render.data_frame
    def tabla_red():
        r = entrenamiento()
        filas = {}
        for nombre, s in r["esquemas"].items():
            for k, v in s["emp"]["tabla"].items():
                filas[f"{nombre} · {k}"] = v
        return _tabla(filas, lang())

    @render.plot
    def graf_red():
        r = entrenamiento()
        nombre, s = next(reversed(r["esquemas"].items()))
        return _grafico_curvas(s["emp"]["curvas"], {"c*": s["emp"]["c_star"], f"0{T('dec')}5": 0.5},
                               T("emp_curves").format(T("scheme")[nombre]), lang())

    # --- prevalence shift / cambio de prevalencia ---
    @reactive.calc
    def barrido():
        Ps = np.linspace(0.01, 0.5, 50)
        filas = []
        for k in [0.75, 1.0, 1.25, 1.5]:
            for P in Ps:
                r = umbral.desde_matriz(input.vp(), input.fn(), input.fp(), input.vn(), P=P, kappa=k)
                filas.append({"kappa": k, "P": P, "c*": r["c_star"],
                              "F(c0)": r["tabla"]["c0 (red)"]["F"], "F(c*)": r["tabla"]["c* (propuesto)"]["F"]})
        return pd.DataFrame(filas)

    @render.plot
    def graf_prev():
        df = barrido()
        fig, ax = plt.subplots(figsize=(7, 4))
        for k, g in df.groupby("kappa"):
            ax.plot(g["P"], g["c*"], label=f"κ = {k}")
        ax.axhline(0.5, ls=":", color="gray")
        ax.set_xlabel(T("prev_axis")); ax.set_ylabel("c*(P)"); ax.legend(); fig.tight_layout()
        return fig

    @render.data_frame
    def tabla_prev():
        df = barrido()
        return df[df["kappa"] == 1.0].iloc[::7].round(4)


app = App(app_ui, server)
