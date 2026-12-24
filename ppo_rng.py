"""Zufall aus zählerbasiertem SplitMix64: der Wert hängt nur von (Zufalls-Seed, Strom, Lauf, Zähler) ab.

Nur ganzzahlige Operationen (uint64, Überlauf modulo 2^64) und eine Division durch eine Zweierpotenz: auf jeder Plattform bitgleich."""

import numpy as np

_G = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11, _S32 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11), np.uint64(32)
_MASK = (1 << 64) - 1


def splitmix_u64(seed: int, idx) -> np.ndarray:
    """Wert Nummer idx (ab 0) der SplitMix64-Folge mit Startwert `seed`."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed & _MASK) + (np.asarray(idx, dtype=np.uint64) + np.uint64(1)) * _G
        z = (z ^ (z >> _S30)) * _C1
        z = (z ^ (z >> _S27)) * _C2
        return z ^ (z >> _S31)


def uniform(seed: int, strom: int, lauf, zaehler) -> np.ndarray:
    """Gleichverteilt in [0, 1) mit 53 Bit. Zähler-Aufbau: Strom (16 Bit) | Lauf (16 Bit) | Zähler (32 Bit)."""
    idx = (np.uint64(strom) << np.uint64(48)) | (np.asarray(lauf, dtype=np.uint64) << _S32) | np.asarray(zaehler, dtype=np.uint64)
    return (splitmix_u64(seed, idx) >> _S11).astype(np.float64) * (1.0 / float(1 << 53))
