"""Kennzahlen, Läufe für die Ansicht, die vorberechnete Karte und die Urteilssätze der App."""

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import ppo_algorithm as A
import ppo_constants as C
from ppo_scenario import Raster


@dataclass(frozen=True)
class Settings:
    raster: str = C.DEFAULT_RASTER
    K: int = C.DEFAULT_K
    lr: float = C.DEFAULT_LR
    eps: float = C.DEFAULT_EPS
    seed: int = C.DEFAULT_SEED


@lru_cache(maxsize=None)
def raster(name: str) -> Raster:
    return Raster(*C.RASTER[name])


def kennzahlen(m: Raster, r: dict) -> dict:
    """Aus den L Läufen: End-J (Mittel, Standardfehler, Median), Anteil "gut", Mittel über die Lernkurve, r außen, genutzte Durchgänge."""
    end = r["J"][:, -1]
    n = len(end)
    return {
        "J": float(end.mean()),
        "J_se": float(end.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        "J_median": float(np.median(end)),
        "gut": float((end >= m.J_stern - C.GUT_ABSTAND).mean()),
        "flaeche": float(r["J"].mean()),
        "aussen": float(r["aussen"].mean()),
        "genutzt": float(r["genutzt"].mean()),
    }


def training(s: Settings, variante: str, K: int | None = None, L: int = C.LAEUFE_APP) -> dict:
    """L Läufe einer Variante; K überschreibt die Zahl der Durchgänge (für den Bezug mit K = 1)."""
    m = raster(s.raster)
    r = A.lauf(m, A.Einstellung(variante=variante, K=s.K if K is None else K, lr=s.lr, eps=s.eps), s.seed, L)
    out = kennzahlen(m, r)
    out["kurve"] = r["J"].mean(0)
    out["ende"] = r["J"][:, -1].copy()
    return out


def unterschied(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mittel und Standardfehler der paarweisen Differenz a − b (dieselben Läufe, also dieselben Würfe)."""
    d = np.asarray(a) - np.asarray(b)
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0


def zahl(x: float, stellen: int = 1) -> str:
    """Deutsche Schreibweise mit echtem Minuszeichen."""
    t = f"{x:.{stellen}f}".replace(".", ",")
    if t.startswith("-"):
        t = "−" + t[1:] if any(c in "123456789" for c in t) else t[1:]
    return t


def urteil_klemme(K: int, ohne: dict, klemme: dict) -> tuple[str, str]:
    """Verdikt "Was bewirkt die Klemme hier?" als (Art, Text); rein, damit der Test jede Zahl prüfen kann."""
    n = len(ohne["ende"])
    if K == 1:
        return "info", ("Bei **einem** Durchgang greift die Klemme nie: Beim ersten Schritt ist die neue Politik noch die alte (r = 1). "
                        "Beide Läufe sind gleich.")
    d, se = unterschied(klemme["ende"], ohne["ende"])
    werte = f"J = {zahl(klemme['J'])} mit Klemme, {zahl(ohne['J'])} ohne (Mittel über {n} Läufe, K = {K})"
    if abs(d) <= 2 * se:
        return "info", f"**Kein klarer Unterschied:** {werte}. Der Unterschied liegt innerhalb von zwei Standardfehlern (±{zahl(2 * se)})."
    if abs(d) < C.KLEIN:
        return "info", f"**Messbar, aber klein:** {werte}. Der Unterschied beträgt {zahl(abs(d), 2)}."
    if d > 0:
        return "success", f"**Die Klemme hilft hier:** {werte}. Der Unterschied ist größer als zwei Standardfehler."
    return "warning", f"**Die Klemme kostet hier:** {werte}. Der Unterschied ist größer als zwei Standardfehler."


def urteil_wiederverwendung(K: int, einmal: dict, mehrfach: dict, name: str, bezug: str = "einmal genutzt") -> tuple[str, str]:
    """Verdikt "Lohnt es, die Daten K-mal zu nutzen?" für eine Variante gegen K = 1 (`bezug` benennt, womit verglichen wird)."""
    if K == 1:
        return "info", "Jeder Stapel wird einmal genutzt. Stellen Sie mehr Durchgänge ein, um zu vergleichen."
    d, se = unterschied(mehrfach["ende"], einmal["ende"])
    werte = f"{name}, K = {K}: J = {zahl(mehrfach['J'])}; {bezug}: {zahl(einmal['J'])}"
    nachsatz = " Im Mittel über das Training liegt die Kurve aber höher." if mehrfach["flaeche"] - einmal["flaeche"] > 2.0 else ""
    if abs(d) <= 2 * se:
        return "info", f"**Am Ende kein klarer Unterschied:** {werte} (innerhalb von ±{zahl(2 * se)}).{nachsatz}"
    if abs(d) < C.KLEIN:
        return "info", f"**Am Ende nur ein kleiner Unterschied:** {werte}.{nachsatz}"
    if d > 0:
        return "success", f"**Mehrfach nutzen lohnt:** {werte}."
    return "error", f"**Mehrfach nutzen schadet:** {werte}."


def vergleich_karte(paare: list[tuple[int, dict, dict]]) -> dict:
    """paare: (K, Zelle ohne, Zelle Klemme) mit K > 1. Zählt, in wie vielen die Klemme um mehr als zwei Standardfehler besser
    bzw. schlechter ist. Gerechnet ohne Paarung der Läufe (vorsichtig)."""
    besser, schlechter, gleich = [], [], []
    for K, ohne, klemme in paare:
        d = klemme["J"] - ohne["J"]
        se = math.sqrt(ohne["J_se"] ** 2 + klemme["J_se"] ** 2)
        (besser if d > 2 * se else schlechter if d < -2 * se else gleich).append(K)
    return {"besser": besser, "schlechter": schlechter, "gleich": gleich}


def urteil_karte(v: dict, raster_name: str) -> tuple[str, str]:
    """Verdikt "Und wenn die Lernrate passt?" aus den Zählungen von vergleich_karte."""
    n = sum(len(x) for x in v.values())

    def teil(wort: str, ks: list[int]) -> str:
        return f"{wort} bei {len(ks)}" + (f" (K = {', '.join(map(str, ks))})" if 0 < len(ks) < n else "")

    teile = [teil("klar besser", v["besser"]), teil("klar schlechter", v["schlechter"]), teil("ohne klaren Unterschied", v["gleich"])]
    text = (f"Raster {raster_name}, je K die passende unter den sechs Lernraten, verglichen für {n} Zahlen von Durchgängen: Die Klemme ist "
            + ", ".join(teile) + " (Grenze: zwei Standardfehler).")
    if not v["besser"]:
        return "info", "**Mit passender Lernrate ist die Klemme hier am Ende nirgends klar besser.** " + text
    if not v["schlechter"]:
        return "success", "**Auch mit passender Lernrate hilft die Klemme stellenweise.** " + text
    return "info", "**Gemischtes Bild.** " + text


# --- Vorberechnete Karte -----------------------------------------------------------------------------------------------------------------

KARTE_PFAD = Path(__file__).resolve().parent / C.KARTE_DATEI


@lru_cache(maxsize=1)
def karte() -> dict:
    return json.loads(KARTE_PFAD.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def seeds() -> dict:
    """Ausgewählte Zellen mit fünf weiteren Zufalls-Seeds (tools/seeds.py)."""
    return json.loads((KARTE_PFAD.parent / "ppo_seeds.json").read_text(encoding="utf-8"))


def schluessel(raster_name: str, variante: str, K: int, lr: float) -> str:
    """Zelle der Karte. Bei K = 1 sind alle Varianten gleich und unter "ohne" abgelegt."""
    return f"{raster_name}|{'ohne' if K == 1 else variante}|{K}|{lr:g}"


def zelle(raster_name: str, variante: str, K: int, lr: float) -> dict:
    return karte()["zellen"][schluessel(raster_name, variante, K, lr)]


def beste_lernrate(raster_name: str, variante: str, K: int) -> tuple[float, dict]:
    """Lernrate, die auf den eigenen Abstimmläufen am besten war; zurück kommen die Werte der Messläufe (nicht der Abstimmläufe)."""
    lr = max(C.LR_WERTE, key=lambda x: zelle(raster_name, variante, K, x)["J_abstimmung"])
    return lr, zelle(raster_name, variante, K, lr)
