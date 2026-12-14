"""Heurística geométrica multiobjetivo.

Para cada vector de pesos (lambda, mu) de una rejilla se construye un circuito
con técnicas de geometría computacional y se decodifica el conjunto Pareto de
recargas del circuito resultante:

  1. Envolvente convexa (Andrew, O(n log n)) de hub + destinos: el circuito inicial
     es la frontera de la envolvente (un óptimo euclídeo recorre los puntos de la
     envolvente en su orden cíclico).
  2. Inserción más barata de los puntos interiores. El coste de un tramo es el
     escalar lambda*d/ds + (1-lambda)*r/rs + mu*recargas del mejor tramo (directo
     o con parada), de modo que las aristas bloqueadas por zonas no-fly se
     sustituyen por rodeos vía estación.
  3. 2-opt guiado por cruces: primero se examinan los pares de aristas que se
     cortan (test de intersección propia de segmentos, tema 7), después el resto,
     y se completa con Or-opt hasta el óptimo local (common/localsearch.py).
  4. El orden obtenido (y su inverso, porque la batería depende del sentido) se
     decodifica con programación dinámica de etiquetas -> soluciones Pareto
     (d, r, k). La unión de todas las pasadas se filtra por dominancia.
"""
from __future__ import annotations

import time
from typing import List

from common.decode import pareto_decode
from common.geometry import convex_hull
from common.instance import INF, Instance
from common.localsearch import local_search, rotate_to_hub, scalar_matrix
from common.pareto import filter_solutions
from common.solution import Result


def hull_cheapest_insertion(inst: Instance, C) -> List[int]:
    """Circuito inicial: envolvente convexa + inserción más barata del resto."""
    hull = convex_hull(inst.coords[: inst.N + 1])
    tour = hull[:]
    for v in range(inst.N + 1):                       # caso degenerado (< 3 puntos en la envolvente)
        if len(tour) >= 3:
            break
        if v not in tour:
            tour.append(v)
    rest = [v for v in range(inst.N + 1) if v not in tour]
    while rest:
        best = (INF, None, None)
        for p in rest:
            for i in range(len(tour)):
                a, b = tour[i], tour[(i + 1) % len(tour)]
                delta = C[a][p] + C[p][b] - C[a][b]
                if delta < best[0]:
                    best = (delta, p, i)
        _, p, i = best
        tour.insert(i + 1, p)
        rest.remove(p)
    return tour


def construct(inst: Instance, lam: float, mu: float) -> List[int]:
    C = scalar_matrix(inst, lam, mu)
    tour = hull_cheapest_insertion(inst, C)
    local_search(C, tour, pts=inst.coords, guided=True)
    return rotate_to_hub(tour)


def solve(inst: Instance, n_lambda: int = 11, mus=(0.0, 0.5, 2.0), cap_per_k: int = 25, **_) -> Result:
    t0 = time.perf_counter()
    seen = set()
    sols = []
    for mu in mus:
        for i in range(n_lambda):
            lam = i / (n_lambda - 1) if n_lambda > 1 else 0.5
            perm = construct(inst, lam, mu)
            for p in (perm, perm[::-1]):
                key = tuple(p)
                if key in seen:
                    continue
                seen.add(key)
                sols.extend(pareto_decode(inst, p, cap_per_k=cap_per_k))
    sols = filter_solutions(sols)
    return Result(sols, time.perf_counter() - t0, False,
                  {"tours": len(seen), "weight_vectors": n_lambda * len(mus)})
