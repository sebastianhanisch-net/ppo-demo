"""Die Aufgabe: ein Lagerroboter im Klippenraster (Cliff Walking, Sutton & Barto 2018), dieselbe wie in `actor-critic-demo`.

Unten links Start, unten rechts Ziel, dazwischen die Klippe. Mit Wahrscheinlichkeit `rutschen` geht der Schritt quer zur gewählten Richtung.
Der Lerner sieht nur einzelne Übergänge; das volle Modell (P, R) dient allein der exakten Bewertung einer Politik."""

import numpy as np

import ppo_constants as C

NORD, SUED, OST, WEST = range(4)
PFEILE = ("↑", "↓", "→", "←")
_DELTA = ((-1, 0), (1, 0), (0, 1), (0, -1))
_QUER = ((OST, WEST), (OST, WEST), (NORD, SUED), (NORD, SUED))


class Raster:
    def __init__(self, zeilen: int, spalten: int, rutschen: float = C.RUTSCHEN, gamma: float = C.GAMMA):
        self.zeilen, self.spalten, self.rutschen, self.gamma = zeilen, spalten, rutschen, gamma
        self.S, self.A = zeilen * spalten, 4
        self.start = self.zustand(zeilen - 1, 0)
        self.ziel = self.zustand(zeilen - 1, spalten - 1)
        self.klippe = frozenset(self.zustand(zeilen - 1, c) for c in range(1, spalten - 1))
        # Ziehtabellen: je (s, a, Ausgang) mit Ausgang 0 = gerade, 1 und 2 = quer
        self.folge = np.zeros((self.S, 4, 3), dtype=np.int64)
        self.lohn = np.zeros((self.S, 4, 3))
        self.ende = np.zeros((self.S, 4, 3), dtype=bool)
        for s in range(self.S):
            for a in range(4):
                for k, richtung in enumerate((a, *_QUER[a])):
                    ns = self._nachbar(s, richtung)
                    if ns == self.ziel:
                        self.folge[s, a, k], self.lohn[s, a, k], self.ende[s, a, k] = ns, C.LOHN_ZIEL, True
                    elif ns in self.klippe:
                        self.folge[s, a, k], self.lohn[s, a, k] = self.start, C.LOHN_KLIPPE
                    else:
                        self.folge[s, a, k], self.lohn[s, a, k] = ns, C.LOHN_SCHRITT
        # Modell für die exakte Bewertung; vom Ziel aus passiert nichts mehr
        gewicht = (1.0 - rutschen, rutschen / 2.0, rutschen / 2.0)
        self.P = np.zeros((self.S, 4, self.S))
        self.R = np.zeros((self.S, 4))
        for s in range(self.S):
            if s == self.ziel:
                continue
            for a in range(4):
                for k in range(3):
                    self.P[s, a, self.folge[s, a, k]] += gewicht[k]
                    self.R[s, a] += gewicht[k] * self.lohn[s, a, k]
        self.J_stern = float(self.optimale_werte()[self.start])

    def zustand(self, zeile: int, spalte: int) -> int:
        return zeile * self.spalten + spalte

    def _nachbar(self, s: int, richtung: int) -> int:
        r, c = divmod(s, self.spalten)
        nr, nc = r + _DELTA[richtung][0], c + _DELTA[richtung][1]
        if not (0 <= nr < self.zeilen and 0 <= nc < self.spalten):
            return s
        return self.zustand(nr, nc)

    def optimale_werte(self) -> np.ndarray:
        """Wert-Iteration bis zur Änderung unter 1e-12."""
        v = np.zeros(self.S)
        for _ in range(10000):
            neu = (self.R + self.gamma * (self.P * v[None, None, :]).sum(-1)).max(1)
            if np.abs(neu - v).max() < 1e-12:
                return neu
            v = neu
        return v

    def werte(self, pi: np.ndarray) -> np.ndarray:
        """Exakte Zustandswerte je Lauf: (I − γ P_π) v = r_π. pi hat die Form (L, S, A), Rückgabe (L, S)."""
        p = sum(pi[:, :, a, None] * self.P[None, :, a, :] for a in range(4))
        r = (pi * self.R[None]).sum(-1)
        return np.linalg.solve(np.eye(self.S) - self.gamma * p, r[..., None])[..., 0]

    def wert(self, pi: np.ndarray) -> np.ndarray:
        """Exakter Startwert J je Lauf."""
        return self.werte(pi)[:, self.start]
