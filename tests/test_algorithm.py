"""Kern gegen Handrechnung: exp/log, Raster, Vorteile, Gradient, Klemme, KL."""

import math

import numpy as np
import pytest

import ppo_algorithm as A
import ppo_constants as C
from ppo_scenario import NORD, OST, SUED, WEST


def test_exp_und_log_treffen_numpy_auf_die_letzten_stellen():
    x = np.linspace(-60.0, 5.0, 100001)
    assert np.max(np.abs(A.exp_genau(x) / np.exp(x) - 1.0)) < 1e-15
    y = np.concatenate([np.linspace(1e-12, 2.0, 100001), [1e-300, 1.0, 1e10]])
    assert np.max(np.abs(A.log_genau(y) - np.log(y)) / np.maximum(1.0, np.abs(np.log(y)))) < 1e-15


def test_softmax_summiert_zu_eins_und_folgt_der_handrechnung():
    p = A.softmax(np.array([0.0, math.log(3.0), 0.0, 0.0]))
    assert p == pytest.approx([1 / 6, 3 / 6, 1 / 6, 1 / 6])
    assert A.softmax(np.array([0.0, -2000.0])) == pytest.approx([1.0, 0.0])      # kein Überlauf, keine NaN


def test_raster_folgt_der_handrechnung(klein):
    # 3×4: Start = unten links (Zustand 8), Ziel = unten rechts (11), Klippe 9 und 10
    assert (klein.start, klein.ziel, sorted(klein.klippe)) == (8, 11, [9, 10])
    assert klein.folge[8, OST, 0] == 8 and klein.lohn[8, OST, 0] == C.LOHN_KLIPPE      # in die Klippe: zurück an den Start
    assert klein.folge[8, NORD, 0] == 4 and klein.lohn[8, NORD, 0] == C.LOHN_SCHRITT
    assert klein.folge[8, WEST, 0] == 8 and klein.lohn[8, WEST, 0] == C.LOHN_SCHRITT   # Wand: stehen bleiben
    assert klein.ende[7, SUED, 0] and klein.lohn[7, SUED, 0] == C.LOHN_ZIEL
    # Nach Norden rutscht man mit je 5 % nach Osten oder Westen
    assert klein.P[8, NORD, 4] == pytest.approx(0.9)
    assert klein.P[8, NORD, 8] == pytest.approx(0.1)                                    # Osten (Klippe) und Westen (Wand)
    assert klein.R[8, NORD] == pytest.approx(0.9 * -1 + 0.05 * -100 + 0.05 * -1)
    assert np.all(klein.P[klein.ziel] == 0) and np.all(klein.R[klein.ziel] == 0)


def test_bestmoeglicher_wert(klein, gross):
    assert klein.J_stern == pytest.approx(-4.598203, abs=1e-6)
    assert gross.J_stern == pytest.approx(-9.226556, abs=1e-6)


def test_vorteile_von_hand():
    # ein Lauf, ein Strang, drei Schritte; V = 0 überall, γ = 0,5, λ = 0,5, also γλ = 0,25
    r = np.array([[[1.0], [2.0], [4.0]]])
    V0 = np.zeros_like(r)
    nein = np.zeros_like(r, dtype=bool)
    adv = A.vorteile(r, V0, V0, nein, nein, 0.5, 0.5)
    assert adv[0, :, 0] == pytest.approx([1 + 0.25 * (2 + 0.25 * 4), 2 + 0.25 * 4, 4])
    # Episodenende nach dem zweiten Schritt: die Summe läuft nicht darüber hinweg, und nach dem Ziel gibt es keinen Restwert
    ende = nein.copy()
    ende[0, 1, 0] = True
    V2 = np.full_like(r, 10.0)
    adv = A.vorteile(r, V0, V2, ende, nein, 0.5, 0.5)
    assert adv[0, :, 0] == pytest.approx([(1 + 5) + 0.25 * 2, 2, 4 + 5])
    # abgeschnitten (Zeitgrenze): der Restwert bleibt, die Summe läuft trotzdem nicht weiter
    ab = nein.copy()
    ab[0, 1, 0] = True
    adv = A.vorteile(r, V0, V2, nein, ab, 0.5, 0.5)
    assert adv[0, :, 0] == pytest.approx([(1 + 5) + 0.25 * (2 + 5), 2 + 5, 4 + 5])


def _ziel(theta, s, a, p_alt, adv, variante, eps):
    """Ersatzziel Zeile für Zeile, ohne den Code des Kerns."""
    summe = 0.0
    for s_i, a_i, p_i, adv_i in zip(s, a, p_alt, adv):
        r = math.exp(theta[s_i, a_i]) / sum(math.exp(t) for t in theta[s_i]) / p_i
        wert = r * adv_i
        if variante == "klemme":
            wert = min(wert, min(max(r, 1 - eps), 1 + eps) * adv_i)
        summe += wert
    return summe / len(s)


@pytest.mark.parametrize("variante", ["ohne", "klemme"])
def test_gradient_gegen_differenzenquotient(variante):
    gen = np.random.default_rng(3)
    S, N, eps = 3, 40, 0.2
    theta = gen.normal(0, 0.4, (S, 4))
    s, a = gen.integers(0, S, N), gen.integers(0, 4, N)
    p_alt = A.softmax(theta + gen.normal(0, 0.5, (S, 4)))[s, a]
    adv = gen.normal(0, 1, N)
    jetzt = A.softmax(theta)[None]
    q = jetzt[0][s, a] / p_alt
    w = q * adv
    if variante == "klemme":
        w = np.where(A.geklemmt(q, adv, eps), 0.0, w)
        assert A.geklemmt(q, adv, eps).any() and not A.geklemmt(q, adv, eps).all()
    g = A.gradient(jetzt, w[None], s, s * 4 + a)[0]
    h = 1e-6
    for i in range(S):
        for j in range(4):
            d = np.zeros_like(theta)
            d[i, j] = h
            num = (_ziel(theta + d, s, a, p_alt, adv, variante, eps) - _ziel(theta - d, s, a, p_alt, adv, variante, eps)) / (2 * h)
            assert g[i, j] == pytest.approx(num, abs=1e-6)


def test_klemme_greift_nur_in_der_richtung_des_vorteils():
    q = np.array([1.5, 1.5, 0.5, 0.5, 1.0])
    adv = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    assert A.geklemmt(q, adv, 0.2).tolist() == [True, False, False, True, False]


def test_kl_divergenz_von_hand():
    alt = np.array([[[0.5, 0.5, 0.0, 0.0]]])
    neu = np.array([[[0.25, 0.75, 0.0, 0.0]]])
    assert A.kl_divergenz(alt, neu)[0] == pytest.approx(0.5 * math.log(2) + 0.5 * math.log(2 / 3))
    assert A.kl_divergenz(alt, alt)[0] == pytest.approx(0.0)
