"""Análisis de results/raw_results.json: métricas, tablas CSV/LaTeX y gráficas.

Métricas por instancia y algoritmo (media y desviación sobre las réplicas):
  * tiempo de ejecución y memoria pico;
  * hipervolumen 3D (distancia, riesgo, recargas) normalizado con el ideal/nadir de la
    unión de todos los frentes de la instancia (frente de referencia = no dominados de esa unión), y punto de referencia (1.1, 1.1, 1.1);
  * diversidad = distancia euclídea media entre pares de soluciones del frente en el
    espacio de objetivos normalizado;
  * en instancias donde el B&B demuestra optimalidad: fracción del frente óptimo
    recuperada exactamente y brecha de los extremos (mín. distancia / mín. riesgo).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib                                   # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402

from common.instance import load_instance           # noqa: E402
from common.pareto import (hypervolume_3d, mean_pairwise_distance,  # noqa: E402
                           nondominated_indices, normalize, reference_bounds)
from common.plotting import draw_map                # noqa: E402
from common.solution import Solution                # noqa: E402

COL = {"exact_bb": "#1b4f9c", "geo_heuristic": "#d98c1f", "metaheuristic": "#2a9d8f"}
MARK = {"exact_bb": "o", "geo_heuristic": "s", "metaheuristic": "^"}
LAB = {"exact_bb": "B&B exacto", "geo_heuristic": "Heurística geométrica", "metaheuristic": "NSGA-II"}
TLAB = {"exact_bb": r"B\&B", "geo_heuristic": "Geom\u00e9trica", "metaheuristic": "NSGA-II"}
ALGS = ["exact_bb", "geo_heuristic", "metaheuristic"]
REQUIRED = (10, 15, 20, 25)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})


def fmt_time(t, tl=False):
    s = f"{t:.3f}" if t < 0.1 else f"{t:.2f}" if t < 10 else f"{t:.1f}"
    return s + (r"$^{\ast}$" if tl else "")


def compute(raw):
    rows = []
    insts = sorted(raw["instances"].items(), key=lambda kv: kv[1]["N"])
    for name, e in insts:
        sets = [r["front"] for a in e["algos"].values() for r in a["runs"] if r["front"]]
        ideal, nadir = reference_bounds(sets)
        union = [tuple(p) for S in sets for p in S]
        uni_front = np.array([union[i] for i in nondominated_indices(union)])
        hv_ref = hypervolume_3d(normalize(uni_front, ideal, nadir))
        exact_opt = all(r["optimal"] for r in e["algos"]["exact_bb"]["runs"])
        opt_front = np.array(e["algos"]["exact_bb"]["runs"][0]["front"]) if exact_opt else None
        for alg in ALGS:
            a = e["algos"][alg]
            hv, dv, sz, hit, gd, gr = [], [], [], [], [], []
            for r in a["runs"]:
                F = np.array(r["front"]).reshape(-1, 3)
                Fn = normalize(F, ideal, nadir) if len(F) else F
                hv.append(hypervolume_3d(Fn) if len(F) else 0.0)
                dv.append(mean_pairwise_distance(Fn) if len(F) else 0.0)
                sz.append(len(F))
                if exact_opt and len(F):
                    hit.append(np.mean([np.any(np.all(np.abs(F - p) < 1e-6 * (1 + np.abs(p)), axis=1))
                                        for p in opt_front]))
                    gd.append(100 * (F[:, 0].min() / opt_front[:, 0].min() - 1))
                    gr.append(100 * (F[:, 1].min() / opt_front[:, 1].min() - 1))
            ts = [r["time"] for r in a["runs"]]
            rows.append(dict(
                instance=name, N=e["N"], M=e["M"], polygons=e["polygons"], algo=alg,
                time_mean=np.mean(ts), time_std=np.std(ts, ddof=1) if len(ts) > 1 else 0.0,
                mem_mb=a["peak_mem_mb"], size_mean=np.mean(sz), size_min=min(sz), size_max=max(sz),
                hv_mean=np.mean(hv), hv_std=np.std(hv, ddof=1) if len(hv) > 1 else 0.0,
                hv_rel=np.mean(hv) / hv_ref if hv_ref > 0 else 0.0, hv_ref=hv_ref,
                div_mean=np.mean(dv), div_std=np.std(dv, ddof=1) if len(dv) > 1 else 0.0,
                optimal=all(r["optimal"] for r in a["runs"]) if alg == "exact_bb" else "",
                hit=np.mean(hit) if hit else "", gap_d=np.mean(gd) if gd else "",
                gap_r=np.mean(gr) if gr else ""))
    return rows


def save_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def latex_tables(rows, raw, out_dir, n_rep):
    def table(selected, label, caption):
        L = [r"\begin{table}[ht]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{rlrrrrrr}", r"\toprule",
             r"$N$ & Algoritmo & Tiempo (s) & Mem. (MB) & $|F|$ & HV & HV/HV$_{ref}$ & Div. \\", r"\midrule"]
        last = None
        for r in selected:
            if last is not None and r["N"] != last:
                L.append(r"\midrule")
            tl = r["algo"] == "exact_bb" and not r["optimal"]
            L.append(f"{r['N'] if r['N'] != last else ''} & {TLAB[r['algo']]} & "
                     f"{fmt_time(r['time_mean'], tl)} $\\pm$ {fmt_time(r['time_std'])} & {r['mem_mb']:.1f} & "
                     f"{r['size_mean']:.1f} & {r['hv_mean']:.3f} & {r['hv_rel']:.2f} & {r['div_mean']:.3f} \\\\")
            last = r["N"]
        L += [r"\bottomrule", r"\end{tabular}",
              rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
        return "\n".join(L)

    cap = (f"Media de {n_rep} r\\'eplicas (tiempo: $\\pm$ desv. t\\'ipica). $|F|$: tama\\~no medio del frente; "
           r"HV: hipervolumen normalizado; Div.: distancia media entre soluciones. "
           f"$^{{\\ast}}$ el B\\&B agot\\'o el l\\'imite de {raw['time_limit']:g}\\,s (frente parcial).")
    main = [r for r in rows if r["N"] in REQUIRED]
    with open(os.path.join(out_dir, "tabla_main.tex"), "w") as fh:
        fh.write(table(main, "tab:res", cap))
    with open(os.path.join(out_dir, "tabla_full.tex"), "w") as fh:
        fh.write(table(rows, "tab:full", cap + " Incluye las instancias auxiliares $N=8,12$."))
    # instancias
    L = [r"\begin{tabular}{rrrrrr}", r"\toprule",
         r"Instancia & Destinos $N$ & Estaciones & Zonas no-fly & Aristas bloq. & $Q$ \\", r"\midrule"]
    for name, e in sorted(raw["instances"].items(), key=lambda kv: kv[1]["N"]):
        L.append(f"\\texttt{{{name.replace('_', chr(92) + '_')}}} & {e['N']} & {e['M']} & {e['polygons']} & "
                 f"{e['blocked_edges']} & {e['Q']:g} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out_dir, "tabla_instancias.tex"), "w") as fh:
        fh.write("\n".join(L))
    # brecha frente al óptimo
    L = [r"\begin{tabular}{rlrrr}", r"\toprule",
         r"$N$ & Algoritmo & Frente \'optimo recuperado & Brecha m\'in. dist. & Brecha m\'in. riesgo \\", r"\midrule"]
    for r in rows:
        if r["hit"] != "" and r["algo"] != "exact_bb":
            L.append(f"{r['N']} & {TLAB[r['algo']]} & {100 * r['hit']:.0f}\\,\\% & "
                     f"{abs(r['gap_d']) + 0.0:.2f}\\,\\% & {abs(r['gap_r']) + 0.0:.2f}\\,\\% \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out_dir, "tabla_gap.tex"), "w") as fh:
        fh.write("\n".join(L))


def panel_time(ax, rows, tl):
    Ns = sorted({r["N"] for r in rows})
    for alg in ALGS:
        rs = sorted([r for r in rows if r["algo"] == alg], key=lambda r: r["N"])
        x = [r["N"] for r in rs]
        y = np.array([r["time_mean"] for r in rs])
        s = np.array([r["time_std"] for r in rs])
        ax.errorbar(x, y, yerr=s, color=COL[alg], marker=MARK[alg], ms=4.5, lw=1.3, capsize=2,
                    label=LAB[alg], mfc=COL[alg])
        if alg == "exact_bb":
            for r in rs:
                if not r["optimal"]:
                    ax.plot(r["N"], r["time_mean"], marker="o", ms=6.5, mfc="white", mec=COL[alg], zorder=5)
    ax.axhline(tl, color="#777", ls="--", lw=0.9)
    ax.text(Ns[0], tl * 1.15, f"límite {tl:g} s", fontsize=6.5, color="#555")
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.set_xlabel("Destinos $N$")
    ax.set_ylabel("Tiempo medio (s, escala log)")
    ax.set_title("Tiempo vs. $N$")


def panel_bars(ax, rows, key, std_key, ylabel, title):
    Ns = sorted({r["N"] for r in rows})
    w = 0.26
    for i, alg in enumerate(ALGS):
        rs = {r["N"]: r for r in rows if r["algo"] == alg}
        ax.bar(np.arange(len(Ns)) + (i - 1) * w, [rs[n][key] for n in Ns], w, yerr=[rs[n][std_key] for n in Ns],
               color=COL[alg], label=LAB[alg], error_kw=dict(lw=0.8, capsize=1.5), edgecolor="white", lw=0.4)
    ax.set_xticks(np.arange(len(Ns)))
    ax.set_xticklabels(Ns)
    ax.set_xlabel("Destinos $N$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)


def figures(rows, raw, out):
    os.makedirs(out, exist_ok=True)
    tl = raw["time_limit"]
    # --- individuales (grandes, para el repositorio)
    for fname, fn in (("time_vs_n.png", lambda ax: panel_time(ax, rows, tl)),
                      ("hypervolume.png", lambda ax: panel_bars(ax, rows, "hv_mean", "hv_std", "Hipervolumen normalizado", "Hipervolumen dominado")),
                      ("diversity.png", lambda ax: panel_bars(ax, rows, "div_mean", "div_std", "Distancia media entre soluciones", "Diversidad del frente"))):
        fig, ax = plt.subplots(figsize=(4.6, 3.3))
        fn(ax)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, fname), dpi=200)
        plt.close(fig)
    # --- combinada (para la memoria)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45))
    panel_time(axs[0], rows, tl)
    panel_bars(axs[1], rows, "hv_mean", "hv_std", "HV normalizado", "Hipervolumen")
    panel_bars(axs[2], rows, "div_mean", "div_std", "Dist. media entre soluciones", "Diversidad")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(out, "metrics_combined.png"), dpi=220)
    plt.close(fig)

    # --- frentes de Pareto (proyección distancia-riesgo; tamaño del marcador ~ recargas)
    insts = sorted(raw["instances"].items(), key=lambda kv: kv[1]["N"])
    sel = [(n, e) for n, e in insts if e["N"] in REQUIRED]
    fig, axs = plt.subplots(1, len(sel), figsize=(7.0, 2.35))
    for ax, (name, e) in zip(np.atleast_1d(axs), sel):
        for alg in ALGS:
            F = np.array(e["algos"][alg]["runs"][0]["front"]).reshape(-1, 3)
            if len(F) == 0:
                continue
            ax.scatter(F[:, 0], F[:, 1], s=12 + 14 * (F[:, 2] - F[:, 2].min() if len(F) else 0), color=COL[alg],
                       marker=MARK[alg], alpha=0.8, label=LAB[alg], edgecolor="white", lw=0.3)
        ax.ticklabel_format(useOffset=False)
        ax.set_title(f"$N={e['N']}$")
        ax.set_xlabel("Distancia")
    np.atleast_1d(axs)[0].set_ylabel("Riesgo")
    h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(out, "pareto_fronts.png"), dpi=220)
    plt.close(fig)

    # --- rutas de ejemplo (N=20): menor distancia y menor riesgo del NSGA-II
    name20 = [n for n, e in insts if e["N"] == 20]
    if name20:
        e = raw["instances"][name20[0]]
        inst = load_instance(e["path"])
        run = e["algos"]["metaheuristic"]["runs"][0]
        sols = [Solution(tuple(p), tuple(s), tuple(o)) for o, (p, s) in zip(run["front"], run["routes"])]
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.45))
        for ax, idx, ttl in ((axs[0], int(np.argmin([s.obj[0] for s in sols])), "Menor distancia"),
                             (axs[1], int(np.argmin([s.obj[1] for s in sols])), "Menor riesgo")):
            s = sols[idx]
            draw_map(ax, inst, s, f"{ttl}: d={s.obj[0]:.0f}, r={s.obj[1]:.0f}, recargas={s.obj[2]}", labels=False)
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(os.path.join(out, "routes_example.png"), dpi=220)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw_results.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--report-dir", default="report")
    args = ap.parse_args()
    with open(args.raw) as fh:
        raw = json.load(fh)
    rows = compute(raw)
    save_csv(rows, os.path.join(args.out, "summary.csv"))
    os.makedirs(args.report_dir, exist_ok=True)
    latex_tables(rows, raw, args.report_dir, raw["replicas"])
    figures(rows, raw, os.path.join(args.out, "figures"))
    # fronts de la réplica 0 para el repositorio
    fdir = os.path.join(args.out, "fronts")
    os.makedirs(fdir, exist_ok=True)
    for name, e in raw["instances"].items():
        for alg in ALGS:
            with open(os.path.join(fdir, f"{name}_{alg}.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["distancia", "riesgo", "recargas"])
                for p in sorted(e["algos"][alg]["runs"][0]["front"]):
                    w.writerow([f"{p[0]:.4f}", f"{p[1]:.4f}", int(p[2])])
    print(f"summary.csv, figuras y tablas LaTeX generados ({len(rows)} filas)")


if __name__ == "__main__":
    main()
