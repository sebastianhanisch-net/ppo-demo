"""PPO mit Softmax-Tabelle und gelernter Kritiker-Tabelle, über L unabhängige Läufe vektorisiert.

Je Iteration: UMGEBUNGEN × SCHRITTE echte Schritte sammeln, Vorteile mit GAE(λ) schätzen und je Lauf normieren, dann K Durchgänge
(Aufstiegsschritte mit Adam) auf demselben Stapel, danach den Kritiker nachziehen.

Varianten:
  "ohne"     Ersatzziel r·A                          (r = π neu / π alt, A = Vorteil)
  "klemme"   min(r·A, clip(r, 1−ε, 1+ε)·A)           (Schulman u. a. 2017, Gleichung 7)
  "abbruch"  wie "ohne", die Durchgänge enden aber, sobald die mittlere KL-Divergenz zur alten Politik die Grenze überschreitet

`exp` und `log` sind hier aus Grundrechenarten gebaut (statt aus der C-Bibliothek), damit die Läufe unter Windows und Linux gleich sind."""

from dataclasses import dataclass

import numpy as np

import ppo_constants as C
import ppo_rng
from ppo_scenario import Raster

STROM_AKTION, STROM_RUTSCHEN = 101, 102

_LN2_HOCH = 6.93147180369123816490e-01
_LN2_TIEF = 1.90821492927058770002e-10
_EXP_KOEFF = tuple(1.0 / f for f in (479001600, 39916800, 3628800, 362880, 40320, 5040, 720, 120, 24, 6, 2, 1, 1))


def exp_genau(x: np.ndarray) -> np.ndarray:
    """e^x für x ≤ 700: x = k·ln 2 + r, Taylor-Reihe bis r^12, dann exakt mit 2^k multipliziert."""
    x = np.maximum(x, -700.0)
    k = np.rint(x * 1.4426950408889634)
    r = (x - k * _LN2_HOCH) - k * _LN2_TIEF
    p = np.full(r.shape, _EXP_KOEFF[0])
    for koeff in _EXP_KOEFF[1:]:
        p *= r
        p += koeff
    return np.ldexp(p, k.astype(np.int32))


def log_genau(x: np.ndarray) -> np.ndarray:
    """ln x für x > 0: x = m·2^k mit m in [√½, √2), ln m = 2·artanh((m−1)/(m+1))."""
    m, k = np.frexp(x)
    klein = m < 0.7071067811865476
    m = np.where(klein, 2.0 * m, m)
    k = (k - klein).astype(np.float64)
    z = (m - 1.0) / (m + 1.0)
    z2 = z * z
    p = np.full(z.shape, 1.0 / 21.0)
    for n in (19, 17, 15, 13, 11, 9, 7, 5, 3, 1):
        p *= z2
        p += 1.0 / n
    return k * _LN2_HOCH + (2.0 * z * p + k * _LN2_TIEF)


def softmax(theta: np.ndarray) -> np.ndarray:
    z = exp_genau(theta - theta.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


@dataclass(frozen=True)
class Einstellung:
    variante: str = "klemme"
    K: int = 4
    lr: float = 0.1
    eps: float = 0.2
    kl_grenze: float = C.KL_GRENZE
    iterationen: int = C.ITERATIONEN


def kl_divergenz(alt: np.ndarray, neu: np.ndarray) -> np.ndarray:
    """Mittlere KL(alt ‖ neu) über die Stichproben je Lauf; alt und neu haben die Form (L, N, A)."""
    neu = np.maximum(neu, 1e-300)
    return (alt * (log_genau(np.maximum(alt, 1e-300)) - log_genau(neu))).sum(-1).mean(1)


def vorteile(belohnung: np.ndarray, V_s: np.ndarray, V_s2: np.ndarray, ende: np.ndarray, abgeschnitten: np.ndarray,
             gamma: float, lam: float) -> np.ndarray:
    """GAE(λ) über die zweite Achse (Zeit). `ende`: Ziel erreicht (kein Restwert). `abgeschnitten`: Episode nach MAXLAENGE beendet
    (Restwert bleibt, die Summe läuft aber nicht in die nächste Episode weiter)."""
    delta = belohnung + gamma * V_s2 * (~ende) - V_s
    adv = np.zeros_like(delta)
    g = np.zeros((delta.shape[0], delta.shape[2]))
    for t in range(delta.shape[1] - 1, -1, -1):
        g = delta[:, t] + gamma * lam * (~(ende[:, t] | abgeschnitten[:, t])) * g
        adv[:, t] = g
    return adv


def gradient(theta_pi: np.ndarray, gewicht: np.ndarray, idx_s: np.ndarray, idx_sa: np.ndarray) -> np.ndarray:
    """Gradient des Mittels über den Stapel: Σ w·∇ log π(a|s) / N mit ∇ = onehot(a) − π(·|s). theta_pi: aktuelle Politik (L, S, A)."""
    L, S, A = theta_pi.shape
    g1 = np.bincount(idx_sa, weights=gewicht.ravel(), minlength=L * S * A).reshape(L, S, A)
    g2 = np.bincount(idx_s, weights=gewicht.ravel(), minlength=L * S).reshape(L, S)
    return (g1 - theta_pi * g2[..., None]) / gewicht.shape[1]


def geklemmt(q: np.ndarray, adv: np.ndarray, eps: float) -> np.ndarray:
    """Wo das Minimum aus r·A und clip(r)·A auf dem konstanten Ast liegt, also keinen Gradienten liefert."""
    return ((adv > 0) & (q > 1 + eps)) | ((adv < 0) & (q < 1 - eps))


def lauf(m: Raster, c: Einstellung, seed: int, L: int) -> dict:
    """L unabhängige Läufe. Rückgabe: J (L, iterationen+1), aussen und genutzt (je (L, iterationen)) und die Endpolitik (L, S, A)."""
    S, A, UMG, T = m.S, m.A, C.UMGEBUNGEN, C.SCHRITTE
    N = UMG * T
    theta = np.zeros((L, S, A))
    V = np.zeros((L, S))
    mom, var = np.zeros_like(theta), np.zeros_like(theta)
    b1, b2 = np.ones(L), np.ones(L)          # 0,9^t und 0,999^t für die Adam-Korrektur
    zust = np.full((L, UMG), m.start)
    alter = np.zeros((L, UMG), dtype=np.int64)
    li = np.arange(L)[:, None]
    basis = (np.arange(L) * S)[:, None]
    J = np.zeros((L, c.iterationen + 1))
    aussen = np.zeros((L, c.iterationen))    # Anteil der Stichproben mit r außerhalb [1−ε, 1+ε] nach der Aktualisierung
    genutzt = np.zeros((L, c.iterationen))   # ausgeführte Durchgänge
    for it in range(c.iterationen):
        pi = softmax(theta)
        J[:, it] = m.wert(pi)
        kum = np.cumsum(pi, axis=-1)
        s_b = np.zeros((L, T, UMG), dtype=np.int64)
        a_b, s2_b = np.zeros_like(s_b), np.zeros_like(s_b)
        r_b = np.zeros((L, T, UMG))
        ende_b = np.zeros((L, T, UMG), dtype=bool)
        ab_b = np.zeros((L, T, UMG), dtype=bool)
        # alle Würfe der Iteration in einem Zug; Zähler = Schritt·Umgebungen + Umgebung
        zaehler = (np.arange(it * T, (it + 1) * T)[:, None] * UMG + np.arange(UMG))[None, :, :]
        wurf_aktion = ppo_rng.uniform(seed, STROM_AKTION, li[:, :, None], zaehler)
        wurf_rutsch = ppo_rng.uniform(seed, STROM_RUTSCHEN, li[:, :, None], zaehler)
        for t in range(T):
            u1, u2 = wurf_aktion[:, t], wurf_rutsch[:, t]
            akt = np.minimum((u1[..., None] >= kum[li, zust]).sum(-1), A - 1)
            aus = (u2 >= 1.0 - m.rutschen).astype(np.int64) + (u2 >= 1.0 - m.rutschen / 2.0)
            s2 = m.folge[zust, akt, aus]
            s_b[:, t], a_b[:, t], s2_b[:, t] = zust, akt, s2
            r_b[:, t] = m.lohn[zust, akt, aus]
            fertig = m.ende[zust, akt, aus]
            alter += 1
            abbruch = (~fertig) & (alter >= C.MAXLAENGE)
            ende_b[:, t], ab_b[:, t] = fertig, abbruch
            neu = fertig | abbruch
            zust = np.where(neu, m.start, s2)
            alter = np.where(neu, 0, alter)
        V_s = V[li[:, :, None], s_b]
        adv = vorteile(r_b, V_s, V[li[:, :, None], s2_b], ende_b, ab_b, m.gamma, C.LAMBDA)
        ziel = (adv + V_s).reshape(L, N)
        s = s_b.reshape(L, N)
        a = a_b.reshape(L, N)
        ad = adv.reshape(L, N)
        ad = (ad - ad.mean(1, keepdims=True)) / (ad.std(1, keepdims=True) + 1e-8)
        idx_s = (basis + s).ravel()
        idx_sa = idx_s * A + a.ravel()
        pi_alt = pi[li, s]                                     # (L, N, A)
        p_alt = np.take_along_axis(pi_alt, a[..., None], -1)[..., 0]
        aktiv = np.ones(L, dtype=bool)
        for _ in range(c.K):
            if not aktiv.any():
                break
            jetzt = softmax(theta)
            q = jetzt[li, s, a] / p_alt
            w = q * ad
            if c.variante == "klemme":
                w = np.where(geklemmt(q, ad, c.eps), 0.0, w)
            g = gradient(jetzt, w, idx_s, idx_sa)
            maske = aktiv[:, None, None]
            b1 = np.where(aktiv, 0.9 * b1, b1)
            b2 = np.where(aktiv, 0.999 * b2, b2)
            mom = np.where(maske, 0.9 * mom + 0.1 * g, mom)
            var = np.where(maske, 0.999 * var + 0.001 * g * g, var)
            richtung = (mom / np.maximum(1 - b1, 0.1)[:, None, None]) / (np.sqrt(var / np.maximum(1 - b2, 0.001)[:, None, None]) + 1e-8)
            theta = theta + np.where(maske, c.lr * richtung, 0.0)
            genutzt[:, it] += aktiv
            if c.variante == "abbruch":
                aktiv &= kl_divergenz(pi_alt, softmax(theta)[li, s]) <= c.kl_grenze
        nachher = softmax(theta)[li, s]
        q = np.take_along_axis(nachher, a[..., None], -1)[..., 0] / p_alt
        aussen[:, it] = ((q > 1 + c.eps) | (q < 1 - c.eps)).mean(1)
        for _ in range(C.KRITIKER_DURCHGAENGE):
            summe = np.bincount(idx_s, weights=(ziel - V[li, s]).ravel(), minlength=L * S).reshape(L, S)
            anzahl = np.bincount(idx_s, minlength=L * S).reshape(L, S)
            V = V + C.LR_KRITIKER * summe / np.maximum(anzahl, 1)
    pi = softmax(theta)
    J[:, -1] = m.wert(pi)
    return {"J": J, "aussen": aussen, "genutzt": genutzt, "politik": pi}
