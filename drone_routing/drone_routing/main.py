#!/usr/bin/env python3
"""Planificador de rutas de dron: punto de entrada único.

Ejemplos:
    python main.py --instance data/instances/inst_n10.json            # los tres algoritmos
    python main.py --instance data/instances/inst_n15.json --algo meta --seed 3
    python main.py --instance mi_instancia.json --algo exact --time-limit 120 --plot

Escribe en ``--out`` (por defecto results/run): el frente de cada algoritmo en CSV/JSON
y, con --plot, la ruta de mejor distancia y la de menor riesgo de cada uno.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exact_bb                                       # noqa: E402
import geo_heuristic                                  # noqa: E402
import metaheuristic                                  # noqa: E402
from common.instance import load_instance             # noqa: E402
from common.solution import validate_solution         # noqa: E402

ALGOS = {"exact": ("exact_bb", exact_bb), "geo": ("geo_heuristic", geo_heuristic),
         "meta": ("metaheuristic", metaheuristic)}


def run_algorithm(key: str, inst, seed: int = 0, time_limit: float = 60.0):
    name, mod = ALGOS[key]
    kw = {"exact": dict(time_limit=time_limit), "geo": {}, "meta": dict(seed=seed)}[key]
    return name, mod.solve(inst, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", required=True, help="archivo de instancia .json")
    ap.add_argument("--algo", default="all", choices=["all", *ALGOS], help="algoritmo a ejecutar")
    ap.add_argument("--time-limit", type=float, default=60.0, help="límite (s) del B&B exacto")
    ap.add_argument("--seed", type=int, default=0, help="semilla del metaheurístico")
    ap.add_argument("--out", default="results/run", help="carpeta de salida")
    ap.add_argument("--plot", action="store_true", help="guardar mapas de rutas (PNG)")
    args = ap.parse_args(argv)

    inst = load_instance(args.instance)
    print(inst.summary())
    os.makedirs(args.out, exist_ok=True)
    keys = list(ALGOS) if args.algo == "all" else [args.algo]

    print(f"\n{'algoritmo':<15}{'tiempo(s)':>10}{'|frente|':>9}{'mín dist':>10}{'mín riesgo':>11}{'mín rec.':>9}  estado")
    for key in keys:
        name, res = run_algorithm(key, inst, args.seed, args.time_limit)
        bad = [e for s in res.solutions for e in validate_solution(inst, s)]
        if bad:
            raise SystemExit(f"{name}: solución inválida -> {bad[0]}")
        F = res.front()
        status = ("óptimo (frente exacto)" if res.optimal else
                  "límite de tiempo (parcial)" if key == "exact" else "aproximación")
        if F:
            print(f"{name:<15}{res.runtime:>10.2f}{len(F):>9}{min(f[0] for f in F):>10.1f}"
                  f"{min(f[1] for f in F):>11.1f}{min(f[2] for f in F):>9d}  {status}")
        else:
            print(f"{name:<15}{res.runtime:>10.2f}{0:>9}  sin solución factible")
        rows = sorted(res.solutions, key=lambda s: s.obj)
        with open(os.path.join(args.out, f"{inst.name}_{name}_front.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["distancia", "riesgo", "recargas", "ruta (nodos)"])
            from common.solution import node_path
            for s in rows:
                w.writerow([f"{s.obj[0]:.4f}", f"{s.obj[1]:.4f}", s.obj[2],
                            "-".join(str(inst.orig_ids[i]) for i in node_path(s))])
        with open(os.path.join(args.out, f"{inst.name}_{name}_front.json"), "w") as fh:
            json.dump({"algorithm": name, "instance": inst.name, "runtime_s": res.runtime,
                       "optimal": res.optimal,
                       "solutions": [{"objectives": list(s.obj), "perm": list(s.perm),
                                      "stops": list(s.stops)} for s in rows]}, fh, indent=1)
        if args.plot and rows:
            from common.plotting import plot_route
            plot_route(inst, min(rows, key=lambda s: s.obj[0]),
                       os.path.join(args.out, f"{inst.name}_{name}_min_dist.png"),
                       f"{name}: menor distancia")
            plot_route(inst, min(rows, key=lambda s: s.obj[1]),
                       os.path.join(args.out, f"{inst.name}_{name}_min_risk.png"),
                       f"{name}: menor riesgo")
    print(f"\nResultados en {args.out}/")


if __name__ == "__main__":
    main()
