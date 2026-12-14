"""NSGA-II adaptado al circuito con recargas (distancia, riesgo, nº de recargas).

Cromosoma = (perm, g):
  * perm: permutación de los destinos (orden de visita);
  * g[v]: estación de recarga usada en el tramo que *llega* a v (-1 = directo);
    g[0] es el tramo final de vuelta al hub. Atar el gen al destino de llegada
    mantiene la decisión coherente cuando el orden cambia.

Decodificación con reparación: si el gen elegido no existe (arista bloqueada por
no-fly) o la batería no alcanza, se sustituye por la mejor opción factible que
permita además continuar el siguiente tramo (reparación lamarckiana: el gen se
reescribe). Si no hay opción alcanzable el individuo es infactible y se compara
con la regla de dominancia con restricciones de Deb (factible > infactible; entre
infactibles gana el de menor violación).

Operadores: torneo binario (rango, crowding), cruce OX sobre la permutación y
uniforme sobre los genes, mutación por swap / inversión / inserción y mutación de
genes de recarga. Se mantiene un archivo externo de soluciones no dominadas.
"""
from __future__ import annotations

import random
import time
from typing import List, Tuple

import numpy as np

from common.decode import nn_permutation
from common.instance import EPS, INF, Instance
from common.pareto import nondominated_indices
from common.solution import Result, Solution

BIGOBJ = 1e6


def _constrained_domination(F: np.ndarray, viol: np.ndarray) -> np.ndarray:
    feas = viol <= 0
    le = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    lt = (F[:, None, :] < F[None, :, :]).any(axis=2)
    pd = le & lt
    fi, fj = feas[:, None], feas[None, :]
    return np.where(fi & fj, pd, np.where(fi & ~fj, True, np.where(~fi & fj, False,
                                                                   viol[:, None] < viol[None, :])))


def _rank_and_crowding(F: np.ndarray, viol: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = len(F)
    dom = _constrained_domination(F, viol)
    cnt = dom.sum(axis=0).astype(int)
    ranks = np.full(n, -1)
    crowd = np.zeros(n)
    cur = np.where(cnt == 0)[0]
    r = 0
    while cur.size:
        ranks[cur] = r
        for m in range(F.shape[1]):
            order = cur[np.argsort(F[cur, m], kind="stable")]
            crowd[order[0]] = crowd[order[-1]] = np.inf
            span = F[order[-1], m] - F[order[0], m]
            if span > 0 and len(order) > 2:
                crowd[order[1:-1]] += (F[order[2:], m] - F[order[:-2], m]) / span
        cnt = cnt - dom[cur].sum(axis=0)
        cnt[cur] = -10 ** 9
        cur = np.where(cnt == 0)[0]
        r += 1
    return ranks, crowd


def solve(inst: Instance, seed: int = 0, pop_size: int = 200, generations: int = None,
          p_cx: float = 0.9, time_limit: float = None, **_) -> Result:
    """generations por defecto = 300 + 20 N (presupuesto proporcional al tamaño)."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    N, Q = inst.N, inst.Q
    if generations is None:
        generations = 300 + 20 * N
    legs, lmap, min_pre = inst.legs, inst.leg_map, inst.min_pre
    ds, rs = inst.scales()
    stations = inst.stations

    def evaluate(perm: List[int], g: List[int]):
        seq = [0] + perm + [0]
        b = Q
        D = R = 0.0
        K = 0
        for i in range(N + 1):
            u, v = seq[i], seq[i + 1]
            opt = lmap[u][v].get(g[v])
            ok = opt is not None and b >= opt[2] - EPS
            if ok and i < N:
                nb = b - opt[2] if opt[5] < 0 else Q - opt[3]
                ok = min_pre[v][seq[i + 2]] <= nb + EPS
            if not ok:
                best, bc = None, INF
                for o in legs[u][v]:
                    if b < o[2] - EPS:
                        continue
                    nb = b - o[2] if o[5] < 0 else Q - o[3]
                    c = o[0] / ds + o[1] / rs + 0.3 * o[4]
                    if i < N and min_pre[v][seq[i + 2]] > nb + EPS:
                        c += 1e3
                    if c < bc:
                        bc, best = c, o
                if best is None:
                    short = (min(o[2] for o in legs[u][v]) - b) / Q if legs[u][v] else 1.0
                    return (BIGOBJ, BIGOBJ, BIGOBJ), short + (N + 1 - i)
                opt = best
                g[v] = opt[5]
            D += opt[0]
            R += opt[1]
            K += opt[4]
            b = b - opt[2] if opt[5] < 0 else Q - opt[3]
        return (D, R, float(K)), 0.0

    def random_gene() -> int:
        return -1 if rng.random() < 0.7 else rng.choice(stations)

    def new_individual(perm=None):
        p = perm[:] if perm is not None else rng.sample(range(1, N + 1), N)
        return [p, [random_gene() for _ in range(N + 1)]]

    # -------- población inicial: aleatoria + voraces con distintos pesos
    pop = [new_individual() for _ in range(pop_size)]
    for i, lam in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
        if i < pop_size:
            pop[i] = new_individual(nn_permutation(inst, lam, 0.0))

    def eval_pop(P):
        F = np.empty((len(P), 3))
        V = np.empty(len(P))
        for i, (p, g) in enumerate(P):
            f, v = evaluate(p, g)
            F[i], V[i] = f, v
        return F, V

    F, V = eval_pop(pop)

    # -------- archivo externo de no dominadas
    arch_F = np.empty((0, 3))
    arch_items: list = []

    def update_archive(P, F_, V_):
        nonlocal arch_F, arch_items
        feas = np.where(V_ <= 0)[0]
        if feas.size == 0:
            return
        cand = np.vstack([arch_F, F_[feas]])
        items = arch_items + [(tuple(P[i][0]), tuple(P[i][1][v] for v in list(P[i][0]) + [0]), tuple(F_[i]))
                              for i in feas]
        idx = nondominated_indices(cand)
        arch_F = cand[idx]
        arch_items = [items[i] for i in idx]

    update_archive(pop, F, V)
    ranks, crowd = _rank_and_crowding(F, V)

    def tournament():
        a, b = rng.randrange(pop_size), rng.randrange(pop_size)
        if ranks[a] != ranks[b]:
            return a if ranks[a] < ranks[b] else b
        return a if crowd[a] >= crowd[b] else b

    def ox(p1, p2):
        n = len(p1)
        a, c = sorted((rng.randrange(n), rng.randrange(n)))
        child = [None] * n
        child[a:c + 1] = p1[a:c + 1]
        seg = set(child[a:c + 1])
        it = iter(x for x in p2 if x not in seg)
        for i in range(n):
            if child[i] is None:
                child[i] = next(it)
        return child

    def mutate(ind):
        p, g = ind
        r = rng.random()
        if N >= 2:
            if r < 0.34:                                   # swap
                i, j = rng.sample(range(N), 2)
                p[i], p[j] = p[j], p[i]
            elif r < 0.67:                                 # inversión (2-opt)
                i, j = sorted(rng.sample(range(N), 2))
                p[i:j + 1] = reversed(p[i:j + 1])
            else:                                          # inserción
                i, j = rng.sample(range(N), 2)
                p.insert(j, p.pop(i))
        pg = 1.5 / (N + 1)
        for v in range(N + 1):
            if rng.random() < pg:
                g[v] = random_gene()

    for gen in range(generations):
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            break
        children = []
        while len(children) < pop_size:
            a, b = pop[tournament()], pop[tournament()]
            if rng.random() < p_cx:
                cp = ox(a[0], b[0])
                cg = [a[1][v] if rng.random() < 0.5 else b[1][v] for v in range(N + 1)]
            else:
                cp, cg = a[0][:], a[1][:]
            child = [cp, cg]
            mutate(child)
            children.append(child)
        Fc, Vc = eval_pop(children)
        update_archive(children, Fc, Vc)
        allP = pop + children
        allF = np.vstack([F, Fc])
        allV = np.concatenate([V, Vc])
        rk, cr = _rank_and_crowding(allF, allV)
        order = np.lexsort((-cr, rk))[:pop_size]
        pop = [allP[i] for i in order]
        F, V = allF[order], allV[order]
        ranks, crowd = _rank_and_crowding(F, V)

    sols = [Solution(p, s, (float(o[0]), float(o[1]), int(round(o[2])))) for (p, s, o) in arch_items]
    return Result(sols, time.perf_counter() - t0, False,
                  {"generations": generations, "pop": pop_size, "evals": pop_size * (generations + 1)})
