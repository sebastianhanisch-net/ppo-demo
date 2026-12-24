"""Randfälle: ein Durchgang, ein Lauf, Klemme ohne Wirkung, Abbruchgrenze 0 und unendlich, größte Lernrate."""

import numpy as np
import pytest

import ppo_algorithm as A


def _lauf(m, variante, K, lr=0.1, L=3, iterationen=6, **kw):
    return A.lauf(m, A.Einstellung(variante=variante, K=K, lr=lr, iterationen=iterationen, **kw), 7, L)


def test_bei_einem_durchgang_sind_alle_varianten_bitgleich(klein):
    ohne = _lauf(klein, "ohne", 1)
    for variante in ("klemme", "abbruch"):
        r = _lauf(klein, variante, 1)
        assert np.array_equal(r["politik"], ohne["politik"]) and np.array_equal(r["J"], ohne["J"])


def test_eine_riesige_klemmbreite_aendert_nichts(klein):
    assert np.array_equal(_lauf(klein, "klemme", 8, eps=1e9)["politik"], _lauf(klein, "ohne", 8)["politik"])


def test_abbruchgrenze_unendlich_heisst_nie_und_null_heisst_nach_dem_ersten_schritt(klein):
    nie = _lauf(klein, "abbruch", 8, kl_grenze=float("inf"))
    assert np.array_equal(nie["politik"], _lauf(klein, "ohne", 8)["politik"])
    assert np.all(nie["genutzt"] == 8)
    sofort = _lauf(klein, "abbruch", 8, kl_grenze=0.0)
    assert np.all(sofort["genutzt"] == 1)
    assert np.array_equal(sofort["politik"], _lauf(klein, "ohne", 1)["politik"])


def test_ein_einzelner_lauf_gleicht_dem_ersten_von_mehreren(klein):
    einer = _lauf(klein, "klemme", 4, L=1)
    mehrere = _lauf(klein, "klemme", 4, L=3)
    assert einer["J"][0] == pytest.approx(mehrere["J"][0], rel=1e-12)


@pytest.mark.parametrize("variante", ["ohne", "klemme", "abbruch"])
def test_groesste_lernrate_und_viele_durchgaenge_bleiben_endlich(gross, variante):
    r = _lauf(gross, variante, 64, lr=1.0, L=2, iterationen=5)
    assert np.isfinite(r["J"]).all() and np.isfinite(r["politik"]).all()
    assert r["politik"].sum(-1) == pytest.approx(np.ones((2, gross.S)))


def test_uniforme_startpolitik_und_werte_zwischen_schlechtestem_und_bestem(klein):
    r = _lauf(klein, "klemme", 4)
    start = klein.wert(np.full((1, klein.S, 4), 0.25))[0]
    assert r["J"][:, 0] == pytest.approx([start] * 3)
    assert (r["J"] <= klein.J_stern + 1e-9).all() and (r["J"] >= -100 / (1 - klein.gamma)).all()
    assert (r["aussen"] >= 0).all() and (r["aussen"] <= 1).all()
