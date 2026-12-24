"""Verdikte an handgesetzten Werten: Schwellen (zwei Standardfehler) und jede Zahl im Text."""

import numpy as np
import pytest

import ppo_evaluation as ev


def _werte(ende, J=None, flaeche=0.0):
    return {"ende": np.array(ende, dtype=float), "J": float(np.mean(ende)) if J is None else J, "flaeche": flaeche}


def test_zahl_schreibt_deutsch_mit_minuszeichen():
    assert ev.zahl(-4.598) == "−4,6"
    assert ev.zahl(12.0, 0) == "12"
    assert ev.zahl(-0.01) == "0,0"


def test_unterschied_paarweise():
    d, se = ev.unterschied(np.array([3.0, 5.0, 7.0]), np.array([1.0, 2.0, 3.0]))
    assert d == pytest.approx(3.0) and se == pytest.approx(1.0 / np.sqrt(3))


def test_klemme_bei_einem_durchgang():
    art, text = ev.urteil_klemme(1, _werte([-5, -5]), _werte([-5, -5]))
    assert art == "info" and "greift die Klemme nie" in text


@pytest.mark.parametrize("klemme,art,wort", [
    ([-6.0, -6.2, -5.8, -6.0], "success", "Die Klemme hilft hier"),
    ([-14.0, -14.2, -13.8, -14.0], "warning", "Die Klemme kostet hier"),
    ([-4.0, -16.0, -5.0, -17.0], "info", "Kein klarer Unterschied"),
    ([-9.8, -10.0, -9.6, -9.8], "info", "Messbar, aber klein"),
])
def test_klemme_drei_faelle(klemme, art, wort):
    ohne = _werte([-10.0, -10.2, -9.8, -10.0])
    a, text = ev.urteil_klemme(16, ohne, _werte(klemme))
    assert a == art and wort in text
    assert ev.zahl(np.mean(klemme)) in text and "−10,0" in text and "K = 16" in text and "4 Läufe" in text


@pytest.mark.parametrize("mehrfach,flaeche,art,wort", [
    ([-6.0, -6.2, -5.8, -6.0], 0.0, "success", "lohnt"),
    ([-40.0, -41.0, -39.0, -40.0], 0.0, "error", "schadet"),
    ([-4.0, -16.0, -5.0, -17.0], 0.0, "info", "kein klarer Unterschied"),
    ([-4.0, -16.0, -5.0, -17.0], 9.0, "info", "Kurve aber höher"),
    ([-9.8, -10.0, -9.6, -9.8], 0.0, "info", "nur ein kleiner Unterschied"),
])
def test_wiederverwendung(mehrfach, flaeche, art, wort):
    einmal = _werte([-10.0, -10.2, -9.8, -10.0])
    a, text = ev.urteil_wiederverwendung(8, einmal, _werte(mehrfach, flaeche=flaeche), "Ohne Klemme")
    assert a == art and wort.lower() in text.lower() and "−10,0" in text
    assert ("Kurve aber höher" in text) == (flaeche > 2)


def test_wiederverwendung_bei_einem_durchgang():
    a, text = ev.urteil_wiederverwendung(1, _werte([-5, -5]), _werte([-5, -5]), "Ohne Klemme")
    assert a == "info" and "einmal genutzt" in text


def _zelle(J, se=0.1):
    return {"J": J, "J_se": se}


def test_vergleich_karte_zaehlt_mit_zwei_standardfehlern():
    paare = [(2, _zelle(-10.0), _zelle(-9.0)), (4, _zelle(-10.0), _zelle(-11.0)), (8, _zelle(-10.0), _zelle(-10.2))]
    assert ev.vergleich_karte(paare) == {"besser": [2], "schlechter": [4], "gleich": [8]}


@pytest.mark.parametrize("v,art,wort", [
    ({"besser": [], "schlechter": [2], "gleich": [4, 8]}, "info", "am Ende nirgends klar besser"),
    ({"besser": [2, 4], "schlechter": [], "gleich": [8]}, "success", "hilft die Klemme stellenweise"),
    ({"besser": [2], "schlechter": [4], "gleich": [8]}, "info", "Gemischtes Bild"),
])
def test_urteil_karte(v, art, wort):
    a, text = ev.urteil_karte(v, "3×4")
    assert a == art and wort in text
    assert "für 3 Zahlen" in text and f"besser bei {len(v['besser'])}" in text and f"schlechter bei {len(v['schlechter'])}" in text
