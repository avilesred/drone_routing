"""Soluciones, evaluación y validación independiente de rutas."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .geometry import segment_hits_polygon
from .instance import EPS, INF, Instance


@dataclass(frozen=True)
class Solution:
    """Circuito hub -> perm[0] -> ... -> perm[-1] -> hub.

    stops[i] es la estación usada en el tramo i-ésimo (-1 = tramo directo);
    hay N+1 tramos. obj = (distancia, riesgo, nº de recargas).
    """
    perm: Tuple[int, ...]
    stops: Tuple[int, ...]
    obj: Tuple[float, float, int]


@dataclass
class Result:
    solutions: List[Solution]
    runtime: float
    optimal: bool = False
    stats: Dict[str, float] = field(default_factory=dict)

    def front(self) -> List[Tuple[float, float, int]]:
        return [s.obj for s in self.solutions]


def evaluate(inst: Instance, perm, stops) -> Optional[Tuple[float, float, int]]:
    """Objetivos de (perm, stops) o None si es infactible (batería / tramo inexistente)."""
    seq = [0] + list(perm) + [0]
    b = inst.Q
    D = R = 0.0
    K = 0
    for i in range(len(seq) - 1):
        opt = inst.leg_map[seq[i]][seq[i + 1]].get(stops[i])
        if opt is None:
            return None
        nb = inst.step(b, opt)
        if nb is None:
            return None
        b = nb
        D += opt[0]
        R += opt[1]
        K += opt[4]
    return (D, R, K)


def node_path(sol: Solution) -> List[int]:
    """Secuencia completa de nodos visitados (incluye estaciones de recarga)."""
    path = [0]
    seq = list(sol.perm) + [0]
    for i, v in enumerate(seq):
        if sol.stops[i] >= 0:
            path.append(sol.stops[i])
        path.append(v)
    return path


def validate_solution(inst: Instance, sol: Solution, tol: float = 1e-6) -> List[str]:
    """Comprobación independiente a partir de los pesos y coordenadas crudos.

    Verifica: circuito hamiltoniano sobre los destinos, ninguna arista toca una zona
    no-fly (se vuelve a aplicar el test de intersección), batería nunca negativa y
    coincidencia de los objetivos declarados.
    """
    errs: List[str] = []
    N = inst.N
    if sorted(sol.perm) != list(range(1, N + 1)):
        errs.append("no visita cada destino exactamente una vez")
        return errs
    if len(sol.stops) != N + 1:
        errs.append("número de tramos incorrecto")
        return errs
    path = node_path(sol)
    if path[0] != 0 or path[-1] != 0 or path.count(0) != 2:
        errs.append("no empieza y termina en el hub (una sola vez)")
    for s in sol.stops:
        if s >= 0 and s not in inst.stations:
            errs.append(f"nodo {s} usado como estación y no lo es")
    b = inst.Q
    D = R = 0.0
    K = 0
    for a, c in zip(path, path[1:]):
        if inst.D[a][c] == INF:
            errs.append(f"arista ({a},{c}) inexistente")
            continue
        for P in inst.polygons:
            if segment_hits_polygon(inst.coords[a], inst.coords[c], P):
                errs.append(f"arista ({a},{c}) intersecta una zona no-fly")
                break
        e = inst.E[a][c]
        if b < e - tol:
            errs.append(f"batería insuficiente en ({a},{c}): {b:.3f} < {e:.3f}")
        b -= e
        D += inst.D[a][c]
        R += inst.R[a][c]
        if c in inst.stations:
            K += 1
            b = inst.Q
    if abs(D - sol.obj[0]) > 1e-4 or abs(R - sol.obj[1]) > 1e-4 or K != sol.obj[2]:
        errs.append(f"objetivos declarados {sol.obj} != recalculados {(D, R, K)}")
    return errs
