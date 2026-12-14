"""Branch & Bound multiobjetivo exacto (distancia, riesgo, nº de recargas).

Búsqueda en profundidad sobre el árbol de rutas parciales. Cada nodo es una
etiqueta (d, r, k, b) asociada al estado (conjunto visitado, último nodo).

Poda:
  1. *Cota inferior vectorial*. Para completar la ruta cada nodo pendiente (y el
     hub) necesita un tramo de entrada: sumando el mínimo tramo de entrada
     disponible (desde un nodo pendiente o desde el último) se obtiene una cota
     inferior de la distancia y del riesgo restantes. La suma análoga del consumo
     de batería da una cota de recargas: ceil((E_min - b) / Q). Si algún punto
     del archivo de soluciones domina (débilmente) el vector cota, se poda.
  2. *Dominancia de etiquetas*. En un mismo estado, una etiqueta con d, r, k no
     peores y batería no menor domina a otra (la batería solo amplía las
     continuaciones factibles), por lo que la dominada se descarta.

Con ambas reglas el algoritmo es exacto: devuelve el frente de Pareto completo
si termina antes del límite de tiempo (``optimal=True``); si no, devuelve el
archivo de soluciones hallado hasta ese momento (``optimal=False``, modo anytime).
"""
from __future__ import annotations

import math
import time
from typing import List

import numpy as np

from common.decode import nn_permutation, pareto_decode
from common.instance import EPS, INF, Instance
from common.localsearch import local_search, rotate_to_hub, scalar_matrix
from common.pareto import filter_solutions
from common.solution import Result, Solution


class _Timeout(Exception):
    pass


class _Archive:
    """Archivo de soluciones no dominadas (matriz numpy para podar rápido)."""

    def __init__(self, cap: int = 1024):
        self.A = np.empty((cap, 3))
        self.n = 0
        self.items: list = []

    def covers(self, vec) -> bool:
        """¿Existe una solución del archivo con a <= vec (dominancia débil)?"""
        if self.n == 0:
            return False
        return bool(np.any(np.all(self.A[: self.n] <= np.asarray(vec) + EPS, axis=1)))

    def add(self, vec, perm, stops) -> bool:
        v = np.asarray(vec, dtype=float)
        if self.covers(v):
            return False
        if self.n:
            dom = np.all(v <= self.A[: self.n] + EPS, axis=1)
            if dom.any():
                keep = ~dom
                self.A[: keep.sum()] = self.A[: self.n][keep]
                self.items = [it for it, k in zip(self.items, keep) if k]
                self.n = int(keep.sum())
        if self.n == len(self.A):
            self.A = np.vstack([self.A, np.empty_like(self.A)])
        self.A[self.n] = v
        self.items.append((tuple(perm), tuple(stops), (float(v[0]), float(v[1]), int(round(v[2])))))
        self.n += 1
        return True


def solve(inst: Instance, time_limit: float = 60.0, warm_start: bool = True,
          max_memo_labels: int = 1_500_000, **_) -> Result:
    t0 = time.perf_counter()
    deadline = t0 + time_limit
    N, Q = inst.N, inst.Q
    legs = inst.legs
    ds, rs = inst.scales()
    full = (1 << (N + 1)) - 1

    # tramos de entrada ordenados por coste mínimo (d, r, energía total) para la cota
    in_d = [[] for _ in range(N + 1)]
    in_r = [[] for _ in range(N + 1)]
    in_e = [[] for _ in range(N + 1)]
    for u in range(N + 1):
        for v in range(N + 1):
            if u != v and legs[u][v]:
                in_d[v].append((min(o[0] for o in legs[u][v]), u))
                in_r[v].append((min(o[1] for o in legs[u][v]), u))
                in_e[v].append((min(o[2] + o[3] for o in legs[u][v]), u))
    for lst in (in_d, in_r, in_e):
        for v in range(N + 1):
            lst[v].sort()

    arch = _Archive()
    stats = {"nodes": 0, "pruned_bound": 0, "pruned_dominance": 0, "memo_labels": 0}

    # --- cota superior inicial: vecino más cercano + búsqueda local (2-opt/Or-opt) con
    #     varias ponderaciones. Solo aporta soluciones factibles (cotas superiores): no
    #     afecta a la exactitud, únicamente acelera la poda y mejora el modo anytime.
    if warm_start:
        for mu, lams in ((0.0, (0.0, 0.25, 0.5, 0.75, 1.0)), (2.0, (0.0, 0.5, 1.0))):
            for lam in lams:
                tour = [0] + nn_permutation(inst, lam, mu)
                local_search(scalar_matrix(inst, lam, mu), tour)
                for sol in pareto_decode(inst, rotate_to_hub(tour), cap_per_k=12):
                    arch.add(sol.obj, sol.perm, sol.stops)

    memo: dict = {}
    path: List[int] = []
    stops: List[int] = []
    nodes_counter = [0]
    memo_size = [0]

    def lower_bound(mask, last, b):
        """Cota inferior vectorial (d, r, k) del coste restante; None si no hay completado."""
        allowed = (~mask & full) | (1 << last)
        lbd = lbr = lbe = 0.0
        for v in range(N + 1):
            if v != 0 and (mask >> v) & 1:
                continue                            # ya visitado (el hub siempre cuenta: retorno)
            for c, u in in_d[v]:
                if (allowed >> u) & 1:
                    lbd += c
                    break
            else:
                return None
            for c, u in in_r[v]:
                if (allowed >> u) & 1:
                    lbr += c
                    break
            for c, u in in_e[v]:
                if (allowed >> u) & 1:
                    lbe += c
                    break
        k_lb = max(0, math.ceil((lbe - b) / Q - 1e-9))
        return lbd, lbr, k_lb

    def dfs(mask, last, d, r, k, b):
        nodes_counter[0] += 1
        if (nodes_counter[0] & 255) == 0 and time.perf_counter() > deadline:
            raise _Timeout()
        if mask == full:                            # todos visitados -> volver al hub
            for o in legs[last][0]:
                if b < o[2] - EPS:
                    continue
                arch.add((d + o[0], r + o[1], k + o[4]), path, stops + [o[5]])
            return
        lb = lower_bound(mask, last, b)
        if lb is None or arch.covers((d + lb[0], r + lb[1], k + lb[2])):
            stats["pruned_bound"] += 1
            return
        cands = []
        for v in range(1, N + 1):
            if (mask >> v) & 1:
                continue
            for o in legs[last][v]:
                if b < o[2] - EPS:
                    continue
                nb = b - o[2] if o[5] < 0 else Q - o[3]
                cands.append(((o[0] / ds + o[1] / rs + 0.5 * o[4]), v, o, nb))
        cands.sort(key=lambda c: c[0])
        for _, v, o, nb in cands:
            nd, nr, nk = d + o[0], r + o[1], k + o[4]
            nmask = mask | (1 << v)
            key = nmask * (N + 1) + v
            labs = memo.get(key)
            if labs is None:
                if memo_size[0] < max_memo_labels:
                    memo[key] = [(nd, nr, nk, nb)]
                    memo_size[0] += 1
            else:
                dominated = False
                for (d2, r2, k2, b2) in labs:
                    if d2 <= nd + EPS and r2 <= nr + EPS and k2 <= nk and b2 >= nb - EPS:
                        dominated = True
                        break
                if dominated:
                    stats["pruned_dominance"] += 1
                    continue
                if memo_size[0] < max_memo_labels:
                    before = len(labs)
                    labs[:] = [l for l in labs
                               if not (nd <= l[0] + EPS and nr <= l[1] + EPS and nk <= l[2]
                                       and nb >= l[3] - EPS)]
                    labs.append((nd, nr, nk, nb))
                    memo_size[0] += 1 - (before - len(labs))
            path.append(v)
            stops.append(o[5])
            dfs(nmask, v, nd, nr, nk, nb)
            path.pop()
            stops.pop()

    optimal = True
    try:
        dfs(1, 0, 0.0, 0.0, 0, Q)
    except _Timeout:
        optimal = False

    sols = [Solution(p, s, o) for (p, s, o) in arch.items]
    sols = filter_solutions(sols)
    stats["nodes"] = nodes_counter[0]
    stats["memo_labels"] = memo_size[0]
    return Result(sols, time.perf_counter() - t0, optimal, stats)
