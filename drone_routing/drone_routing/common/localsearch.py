"""Búsqueda local sobre circuitos (2-opt y Or-opt) dada una matriz de costes de tramo.

Compartida por la heurística geométrica y por la cota superior inicial del B&B.
Si se pasan las coordenadas ``pts`` y ``guided=True``, el 2-opt solo examina pares de
aristas que se cruzan (test de intersección propia de segmentos, tema 7): en el plano
euclídeo todo circuito óptimo carece de cruces, así que son los candidatos naturales.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from .geometry import proper_intersection
from .instance import Instance


def two_opt_pass(C, t: List[int], pts: Optional[Sequence] = None, guided: bool = False) -> bool:
    n = len(t)
    improved = False
    for i in range(n - 1):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            a, b, c, d = t[i], t[i + 1], t[j], t[(j + 1) % n]
            if guided and not proper_intersection(pts[a], pts[b], pts[c], pts[d]):
                continue
            if C[a][c] + C[b][d] < C[a][b] + C[c][d] - 1e-9:
                t[i + 1: j + 1] = reversed(t[i + 1: j + 1])
                improved = True
    return improved


def or_opt_pass(C, t: List[int]) -> bool:
    n = len(t)
    improved = False
    for L in (1, 2, 3):
        i = 0
        while i < n:
            if n - L < 3:
                break
            seg = [t[(i + k) % n] for k in range(L)]
            prev, nxt = t[(i - 1) % n], t[(i + L) % n]
            remove_gain = C[prev][seg[0]] + C[seg[-1]][nxt] - C[prev][nxt]
            rest = [x for x in t if x not in seg]
            best_delta, best_pos, best_rev = -1e-9, None, False
            m = len(rest)
            for p in range(m):
                a, b = rest[p], rest[(p + 1) % m]
                if a == prev and b == nxt:
                    continue
                add = C[a][seg[0]] + C[seg[-1]][b] - C[a][b]
                addr = C[a][seg[-1]] + C[seg[0]][b] - C[a][b]
                if add - remove_gain < best_delta:
                    best_delta, best_pos, best_rev = add - remove_gain, p, False
                if addr - remove_gain < best_delta:
                    best_delta, best_pos, best_rev = addr - remove_gain, p, True
            if best_pos is not None:
                s = seg[::-1] if best_rev else seg
                t[:] = rest[: best_pos + 1] + s + rest[best_pos + 1:]
                improved = True
            i += 1
    return improved


def local_search(C, tour: List[int], pts: Optional[Sequence] = None, guided: bool = False,
                 max_rounds: int = 100) -> List[int]:
    """Mejora ``tour`` (lista cíclica) hasta un óptimo local de 2-opt + Or-opt."""
    for _ in range(max_rounds):
        ch = False
        if guided:
            while two_opt_pass(C, tour, pts, guided=True):
                ch = True
        while two_opt_pass(C, tour):
            ch = True
        if or_opt_pass(C, tour):
            ch = True
        if not ch:
            break
    return tour


def scalar_matrix(inst: Instance, lam: float, mu: float, big: float = 1e7):
    """Matriz de coste escalar con las aristas inexistentes penalizadas con ``big``."""
    from .decode import leg_cost_matrix
    C = leg_cost_matrix(inst, lam, mu)
    n = inst.N + 1
    for u in range(n):
        for v in range(n):
            if u != v and C[u][v] == float("inf"):
                C[u][v] = big
    return C


def rotate_to_hub(tour: List[int]) -> List[int]:
    k = tour.index(0)
    return (tour[k:] + tour[:k])[1:]
