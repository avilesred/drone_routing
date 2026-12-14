"""Decodificación de un orden de visita y constructores voraces.

``pareto_decode`` resuelve, para un orden de visita fijo, qué tramos llevan parada
de recarga y en qué estación, devolviendo todo el conjunto Pareto en (distancia,
riesgo, recargas). Es una programación dinámica sobre etiquetas (d, r, k, b),
donde b es la batería restante; una etiqueta A domina a B si es no peor en
d, r, k y tiene al menos tanta batería (monotonía: cualquier continuación factible
para B lo es para A con objetivos no peores).
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from .instance import EPS, INF, Instance
from .pareto import nondominated_indices
from .solution import Solution


def _prune(labels: list, cap_per_k: Optional[int]) -> list:
    labels.sort(key=lambda l: (l[0], l[1], l[2], -l[3]))
    kept: list = []
    for l in labels:
        dominated = False
        for q in kept:
            if q[2] <= l[2] and q[1] <= l[1] + EPS and q[3] >= l[3] - EPS:
                dominated = True
                break
        if not dominated:
            kept.append(l)
    if cap_per_k is not None:
        byk: dict = {}
        for l in kept:
            byk.setdefault(l[2], []).append(l)
        kept = []
        for lst in byk.values():
            if len(lst) > cap_per_k:                  # adelgazamiento espaciado en d
                lst.sort(key=lambda l: l[0])
                step = (len(lst) - 1) / (cap_per_k - 1)
                lst = [lst[int(round(i * step))] for i in range(cap_per_k)]
            kept.extend(lst)
    return kept


def pareto_decode(inst: Instance, perm: Sequence[int], cap_per_k: Optional[int] = None) -> List[Solution]:
    """Conjunto Pareto de recargas para el orden ``perm`` (exacto si cap_per_k es None)."""
    seq = [0] + list(perm) + [0]
    labels = [(0.0, 0.0, 0, inst.Q, None, None)]      # (d, r, k, b, padre, opción)
    for i in range(inst.N + 1):
        opts = inst.legs[seq[i]][seq[i + 1]]
        new = []
        for lab in labels:
            d, r, k, b = lab[0], lab[1], lab[2], lab[3]
            for o in opts:
                if b < o[2] - EPS:
                    continue
                nb = b - o[2] if o[5] < 0 else inst.Q - o[3]
                new.append((d + o[0], r + o[1], k + o[4], nb, lab, o))
        if not new:
            return []
        labels = _prune(new, cap_per_k)
    idx = nondominated_indices([(l[0], l[1], l[2]) for l in labels])
    sols = []
    for i in idx:
        lab = labels[i]
        stops: List[int] = []
        cur = lab
        while cur[4] is not None:
            stops.append(cur[5][5])
            cur = cur[4]
        stops.reverse()
        sols.append(Solution(tuple(perm), tuple(stops), (lab[0], lab[1], lab[2])))
    return sols


def leg_cost_matrix(inst: Instance, lam: float, mu: float = 0.0) -> List[List[float]]:
    """Coste escalar normalizado del mejor tramo u->v: lam*d + (1-lam)*r + mu*recargas."""
    ds, rs = inst.scales()
    n = inst.N + 1
    C = [[INF] * n for _ in range(n)]
    for u in range(n):
        for v in range(n):
            if u != v and inst.legs[u][v]:
                C[u][v] = min(lam * o[0] / ds + (1 - lam) * o[1] / rs + mu * o[4]
                              for o in inst.legs[u][v])
    return C


def nn_permutation(inst: Instance, lam: float, mu: float = 0.0) -> List[int]:
    """Vecino más cercano sobre el coste escalar; arranca en el hub."""
    C = leg_cost_matrix(inst, lam, mu)
    todo = set(range(1, inst.N + 1))
    cur, perm = 0, []
    while todo:
        nxt = min(todo, key=lambda v: C[cur][v])
        perm.append(nxt)
        todo.remove(nxt)
        cur = nxt
    return perm
