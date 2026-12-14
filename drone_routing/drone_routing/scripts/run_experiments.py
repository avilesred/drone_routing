"""Ejecuta los experimentos: R réplicas por (instancia, algoritmo), memoria pico y frentes.

Salida: results/raw_results.json (se analiza luego con scripts/analyze.py).

* Tiempo: media de R réplicas (semillas 0..R-1 para el metaheurístico; los otros dos
  son deterministas, y sus réplicas miden la variabilidad temporal).
* Memoria pico: una réplica adicional con tracemalloc activado (pico de memoria Python
  asignada). Se mide aparte porque tracemalloc ralentiza la ejecución.
* Todas las soluciones devueltas se validan con ``validate_solution``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.instance import load_instance          # noqa: E402
from common.solution import validate_solution      # noqa: E402
from main import ALGOS, run_algorithm              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="data/instances/inst_n*.json")
    ap.add_argument("--replicas", type=int, default=5)
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--out", default="results/raw_results.json")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.instances), key=lambda p: load_instance(p).N)
    raw = {"time_limit": args.time_limit, "replicas": args.replicas, "instances": {}}
    t_start = time.time()
    for path in paths:
        inst = load_instance(path)
        print(f"\n== {inst.summary()}", flush=True)
        entry = {"N": inst.N, "M": inst.M, "polygons": len(inst.polygons), "Q": inst.Q,
                 "blocked_edges": inst.n_blocked, "path": path, "algos": {}}
        for key in ALGOS:
            name = ALGOS[key][0]
            runs = []
            for rep in range(args.replicas):
                _, res = run_algorithm(key, inst, seed=rep, time_limit=args.time_limit)
                errs = [e for s in res.solutions for e in validate_solution(inst, s)]
                if errs:
                    raise SystemExit(f"{name}: solución inválida: {errs[0]}")
                runs.append({"time": res.runtime, "optimal": res.optimal,
                             "front": [list(s.obj) for s in res.solutions],
                             "routes": [[list(s.perm), list(s.stops)] for s in res.solutions],
                             "stats": res.stats})
            tracemalloc.start()
            _, _ = run_algorithm(key, inst, seed=0, time_limit=args.time_limit)
            peak = tracemalloc.get_traced_memory()[1] / 1e6
            tracemalloc.stop()
            entry["algos"][name] = {"runs": runs, "peak_mem_mb": peak}
            ts = [r["time"] for r in runs]
            print(f"  {name:<14} t={sum(ts) / len(ts):8.3f}s  mem={peak:7.1f} MB  "
                  f"|F|={[len(r['front']) for r in runs]}  optimal={all(r['optimal'] for r in runs)}",
                  flush=True)
        raw["instances"][inst.name] = entry
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:                  # guardado incremental
            json.dump(raw, fh)
    print(f"\nTerminado en {time.time() - t_start:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
