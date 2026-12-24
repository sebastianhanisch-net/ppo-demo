"""Die vorberechnete Karte: vollständig, in sich stimmig, und ausgewählte Zellen neu gerechnet gleich."""

import pytest

import ppo_algorithm as A
import ppo_constants as C
import ppo_evaluation as ev


def test_die_karte_hat_jede_zelle_und_passt_zu_den_konstanten():
    daten = ev.karte()
    erwartet = {ev.schluessel(r, v, K, lr) for r in C.RASTER for v in C.VARIANTEN for K in C.K_WERTE for lr in C.LR_WERTE}
    assert set(daten["zellen"]) == erwartet and len(erwartet) == 228
    assert (daten["seed"], daten["laeufe"], daten["iterationen"]) == (C.KARTE_SEED, C.KARTE_LAEUFE, C.ITERATIONEN)
    for name in C.RASTER:
        assert daten["J_stern"][name] == pytest.approx(ev.raster(name).J_stern, abs=1e-6)


def test_jede_zelle_ist_in_sich_stimmig():
    for key, z in ev.karte()["zellen"].items():
        name, variante, K, _lr = key.split("|")
        J_stern = ev.karte()["J_stern"][name]
        assert -2000 <= z["J"] <= J_stern + 1e-6, key
        assert z["J_se"] >= 0 and 0 <= z["gut"] <= 1 and 0 <= z["aussen"] <= 1, key
        assert 1 <= z["genutzt"] <= int(K) + 1e-9, key
        if variante != "abbruch":
            assert z["genutzt"] == int(K), key


@pytest.mark.parametrize("name,variante,K,lr", [
    ("3×4", "ohne", 1, 0.1), ("3×4", "ohne", 4, 0.1), ("3×4", "klemme", 4, 0.3), ("3×4", "abbruch", 8, 0.1),
    ("4×8", "ohne", 2, 0.3), ("4×8", "klemme", 4, 0.1),
])
def test_neu_gerechnete_zellen_stimmen_mit_der_karte(name, variante, K, lr):
    m = ev.raster(name)
    neu = ev.kennzahlen(m, A.lauf(m, A.Einstellung(variante=variante, K=K, lr=lr), C.KARTE_SEED, C.KARTE_LAEUFE))
    alt = ev.zelle(name, variante, K, lr)
    for k, v in neu.items():
        assert v == pytest.approx(alt[k], rel=1e-6, abs=1e-6), k


def test_beste_lernrate_waehlt_nach_den_abstimmlaeufen_und_berichtet_die_messlaeufe():
    lr, werte = ev.beste_lernrate("3×4", "klemme", 16)
    assert all(werte["J_abstimmung"] >= ev.zelle("3×4", "klemme", 16, x)["J_abstimmung"] for x in C.LR_WERTE)
    assert werte == ev.zelle("3×4", "klemme", 16, lr)


def test_eine_zelle_der_seed_pruefung_neu_gerechnet():
    m = ev.raster("4×8")
    neu = ev.kennzahlen(m, A.lauf(m, A.Einstellung(variante="klemme", K=4, lr=0.1), 1005, C.KARTE_LAEUFE))
    alt = ev.seeds()["zellen"][ev.schluessel("4×8", "klemme", 4, 0.1)]["1005"]
    for k, v in alt.items():
        assert neu[k] == pytest.approx(v, rel=1e-6, abs=1e-6), k
