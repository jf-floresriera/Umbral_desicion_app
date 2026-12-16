"""Prevalence-sensitive decision threshold based on the Bayesian Youden index.

Umbral de decisión sensible a la prevalencia basado en el índice de Youden bayesiano.
Identifiers are in Spanish, as in the article's code (Appendix C); documentation is in English.
"""
from . import metricas, binormal, raices, umbral, sinteticos, validacion

__all__ = ["metricas", "binormal", "raices", "umbral", "sinteticos", "validacion"]
