"""Utilidades multiobjetivo: dominancia, filtrado, hipervolumen 3D y diversidad."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

EPS = 1e-9


def dominates(a: Sequence[float], b: Sequence[float], eps: float = EPS) -> bool:
    better = False
    for x, y in zip(a, b):
        if x > y + eps:
            return False
        if x < y - eps:
            better = True
    return better


def nondominated_indices(points: Sequence[Sequence[float]], eps: float = EPS) -> List[int]:
    """Índices de los puntos no dominados (se conserva uno por vector repetido)."""
    if len(points) == 0:
        return []
    P = np.asarray(points, dtype=float)
    le = (P[:, None, :] <= P[None, :, :] + eps).all(axis=2)
    lt = (P[:, None, :] < P[None, :, :] - eps).any(axis=2)
    dominated = (le & lt).any(axis=0)
    keep: List[int] = []
    for j in range(len(P)):
        if dominated[j]:
            continue
        if any(np.all(np.abs(P[i] - P[j]) <= eps) for i in keep):
            continue
        keep.append(j)
    return keep


def filter_solutions(solutions):
    idx = nondominated_indices([s.obj for s in solutions])
    return [solutions[i] for i in idx]


def reference_bounds(point_sets: Sequence[Sequence[Sequence[float]]]) -> Tuple[np.ndarray, np.ndarray]:
    """Ideal y nadir de la unión de todos los frentes devueltos (todo queda en [0, 1])."""
    F = np.asarray([tuple(p) for S in point_sets for p in S], dtype=float)
    return F.min(axis=0), F.max(axis=0)


def normalize(points: Sequence[Sequence[float]], ideal: np.ndarray, nadir: np.ndarray) -> np.ndarray:
    span = np.where(nadir - ideal > 1e-12, nadir - ideal, 1.0)
    return (np.asarray(points, dtype=float) - ideal) / span


def _hv2d(points: np.ndarray, ref: Sequence[float]) -> float:
    pts = sorted(map(tuple, points), key=lambda p: (p[0], p[1]))
    hv, best_y = 0.0, ref[1]
    for x, y in pts:
        if y < best_y:
            hv += (ref[0] - x) * (best_y - y)
            best_y = y
    return hv


def hypervolume_3d(points: np.ndarray, ref: Sequence[float] = (1.1, 1.1, 1.1)) -> float:
    """Hipervolumen exacto (minimización) por barrido en la tercera coordenada."""
    P = np.asarray(points, dtype=float)
    if P.size == 0:
        return 0.0
    P = P[np.all(P < np.asarray(ref) - 1e-12, axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 2], kind="stable")]
    hv = 0.0
    for i in range(len(P)):
        z_hi = P[i + 1, 2] if i + 1 < len(P) else ref[2]
        depth = z_hi - P[i, 2]
        if depth > 0:
            hv += _hv2d(P[: i + 1, :2], ref) * depth
    return hv


def mean_pairwise_distance(Pn: np.ndarray) -> float:
    """Distancia euclídea media entre pares de soluciones (espacio normalizado)."""
    P = np.asarray(Pn, dtype=float)
    n = len(P)
    if n < 2:
        return 0.0
    diff = P[:, None, :] - P[None, :, :]
    D = np.sqrt((diff ** 2).sum(axis=2))
    return float(D.sum() / (n * (n - 1)))
