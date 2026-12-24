"""Unabhängiger Rechenweg: dasselbe Training noch einmal in reinem Python, Schritt für Schritt (eigene Zufallsfolge, eigenes Raster,
eigene Ableitung), und die exakte Bewertung durch wiederholtes Einsetzen statt Gleichungssystem."""

import math

import numpy as np
import pytest

import ppo_algorithm as A
import ppo_constants as C

M64 = (1 << 64) - 1


def _wurf(seed, strom, lauf, zaehler):
    idx = (strom << 48) | (lauf << 32) | zaehler
    z = (seed + (idx + 1) * 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    z ^= z >> 31
    return (z >> 11) / float(1 << 53)


def _schritt(zeilen, spalten, s, richtung):
    """(Folgezustand, Belohnung, Ziel erreicht) für eine tatsächlich gegangene Richtung 0=N, 1=S, 2=O, 3=W."""
    r, c = divmod(s, spalten)
    dr, dc = [(-1, 0), (1, 0), (0, 1), (0, -1)][richtung]
    if 0 <= r + dr < zeilen and 0 <= c + dc < spalten:
        r, c = r + dr, c + dc
    if r == zeilen - 1 and c == spalten - 1:
        return r * spalten + c, 10.0, True
    if r == zeilen - 1 and 0 < c:
        return (zeilen - 1) * spalten, -100.0, False
    return r * spalten + c, -1.0, False


def _pi(zeile):
    m = max(zeile)
    z = [math.exp(t - m) for t in zeile]
    return [x / sum(z) for x in z]


def _referenz(zeilen, spalten, variante, K, lr, eps, seed, lauf, iterationen):
    S = zeilen * spalten
    start = (zeilen - 1) * spalten
    theta = [[0.0] * 4 for _ in range(S)]
    mom = [[0.0] * 4 for _ in range(S)]
    var = [[0.0] * 4 for _ in range(S)]
    V = [0.0] * S
    t_adam = 0
    zust = [start] * 8
    alter = [0] * 8
    quer = [(2, 3), (2, 3), (0, 1), (0, 1)]
    genutzt = []
    for it in range(iterationen):
        pi_alt = [_pi(theta[s]) for s in range(S)]
        straenge = [[] for _ in range(8)]
        for t in range(32):
            for u in range(8):
                zaehler = (it * 32 + t) * 8 + u
                s = zust[u]
                w1, w2 = _wurf(seed, 101, lauf, zaehler), _wurf(seed, 102, lauf, zaehler)
                a, kum = 0, pi_alt[s][0]
                while w1 >= kum and a < 3:
                    a += 1
                    kum += pi_alt[s][a]
                richtung = a if w2 < 1.0 - 0.1 else quer[a][0] if w2 < 1.0 - 0.05 else quer[a][1]
                s2, lohn, fertig = _schritt(zeilen, spalten, s, richtung)
                alter[u] += 1
                ab = not fertig and alter[u] >= 100
                straenge[u].append((s, a, s2, lohn, fertig, ab))
                if fertig or ab:
                    zust[u], alter[u] = start, 0
                else:
                    zust[u] = s2
        stapel = []
        for strang in straenge:
            g, adv = 0.0, [0.0] * len(strang)
            for t in range(len(strang) - 1, -1, -1):
                s, a, s2, lohn, fertig, ab = strang[t]
                delta = lohn + (0.0 if fertig else 0.95 * V[s2]) - V[s]
                g = delta + (0.0 if fertig or ab else 0.95 * 0.95 * g)
                adv[t] = g
            stapel += [(st[0], st[1], adv[t], adv[t] + V[st[0]]) for t, st in enumerate(strang)]
        N = len(stapel)
        mittel = sum(x[2] for x in stapel) / N
        streu = math.sqrt(sum((x[2] - mittel) ** 2 for x in stapel) / N)
        norm = [(x[2] - mittel) / (streu + 1e-8) for x in stapel]
        schritte = 0
        for _ in range(K):
            jetzt = [_pi(theta[s]) for s in range(S)]
            g = [[0.0] * 4 for _ in range(S)]
            for (s, a, _a, _z), A_i in zip(stapel, norm):
                r = jetzt[s][a] / pi_alt[s][a]
                gewicht = r * A_i / N
                if variante == "klemme" and ((A_i > 0 and r > 1 + eps) or (A_i < 0 and r < 1 - eps)):
                    gewicht = 0.0
                for b in range(4):
                    g[s][b] += gewicht * ((1.0 if b == a else 0.0) - jetzt[s][b])
            t_adam += 1
            for s in range(S):
                for b in range(4):
                    mom[s][b] = 0.9 * mom[s][b] + 0.1 * g[s][b]
                    var[s][b] = 0.999 * var[s][b] + 0.001 * g[s][b] ** 2
                    theta[s][b] += lr * (mom[s][b] / (1 - 0.9 ** t_adam)) / (math.sqrt(var[s][b] / (1 - 0.999 ** t_adam)) + 1e-8)
            schritte += 1
            if variante == "abbruch":
                kl = 0.0
                for (s, a, _a, _z) in stapel:
                    neu = _pi(theta[s])
                    kl += sum(p * math.log(p / q) for p, q in zip(pi_alt[s], neu) if p > 0)
                if kl / N > 0.02:
                    break
        genutzt.append(schritte)
        for _ in range(4):
            summe, anzahl = [0.0] * S, [0] * S
            for (s, _a, _b, ziel) in stapel:
                summe[s] += ziel - V[s]
                anzahl[s] += 1
            V = [V[s] + 0.5 * summe[s] / max(anzahl[s], 1) for s in range(S)]
    return [_pi(theta[s]) for s in range(S)], genutzt


@pytest.mark.parametrize("variante,K,lr", [("ohne", 1, 0.3), ("ohne", 6, 0.1), ("klemme", 6, 0.3), ("abbruch", 16, 0.3)])
def test_kern_gegen_referenz_in_reinem_python(klein, variante, K, lr):
    r = A.lauf(klein, A.Einstellung(variante=variante, K=K, lr=lr, iterationen=4), 11, 3)
    for lauf in range(3):
        politik, genutzt = _referenz(3, 4, variante, K, lr, 0.2, 11, lauf, 4)
        assert r["politik"][lauf] == pytest.approx(np.array(politik), abs=1e-9)
        assert r["genutzt"][lauf].tolist() == genutzt


def test_referenz_trifft_auch_die_neunte_bis_zwoelfte_iteration_auf_dem_grossen_raster(gross):
    r = A.lauf(gross, A.Einstellung("klemme", K=3, lr=0.3, iterationen=12), 5, 1)
    politik, _ = _referenz(4, 8, "klemme", 3, 0.3, 0.2, 5, 0, 12)
    assert r["politik"][0] == pytest.approx(np.array(politik), abs=1e-8)


def test_exakter_wert_gegen_wiederholtes_einsetzen(klein):
    gen = np.random.default_rng(1)
    pi = A.softmax(gen.normal(0, 1.0, (5, klein.S, 4)))
    v_exakt = klein.werte(pi)
    for lauf in range(5):
        v = np.zeros(klein.S)
        for _ in range(1500):
            v = np.array([sum(pi[lauf, s, a] * (klein.R[s, a] + C.GAMMA * klein.P[s, a] @ v) for a in range(4)) for s in range(klein.S)])
        assert v_exakt[lauf] == pytest.approx(v, abs=1e-8)


def test_bestmoeglicher_wert_gegen_strategie_iteration(klein, gross):
    for m in (klein, gross):
        politik = np.zeros(m.S, dtype=int)
        for _ in range(100):
            P = m.P[np.arange(m.S), politik]
            v = np.linalg.solve(np.eye(m.S) - m.gamma * P, m.R[np.arange(m.S), politik])
            neu = (m.R + m.gamma * m.P @ v).argmax(1)
            if np.array_equal(neu, politik):
                break
            politik = neu
        assert m.J_stern == pytest.approx(v[m.start], abs=1e-9)
