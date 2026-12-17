"""LaTeX rows of the two simulated-counts tables, and the appendix numbers quoted in the text.

Reads the result files written by run_models.py and writes paper_tables/*.tex. The two tables are those of
simulated_data_revised.ipynb (results/main.json holds the same samples' metrics). Every number is a median over
training runs unless a range is given; ranges are min-max over runs.
"""
import json
import os
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "paper_tables")
os.makedirs(OUT, exist_ok=True)
MODELS = [("CountsDiff", "cd_cos"), ("Gaussian", "g_lin_eps_raw"), ("Masked", "masked_pm")]


def load(name):
    return json.load(open(os.path.join(HERE, "results", name)))


def sel(rows, arm, cap="small", steps=4000):
    return [r for r in rows if r["arm"] == arm and r["cap"] == cap and r["n_steps"] == steps]


def col(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def med(rows, key):
    """Per-dimension median over runs."""
    return np.median(np.array([r[key] for r in rows]), 0)


def med_range(v, fmt):
    return f"{fmt.format(np.median(v))} [{fmt.format(v.min())}, {fmt.format(v.max())}]"


def pct(x, nd=1):
    """Percentage with ties rounded up. Shares of 4,000 samples often end exactly in 5 (566/4000 = 14.15%),
    and plain float formatting sends such ties up or down depending on the binary representation."""
    q = 10 ** nd
    return f"{np.floor(x * q + 0.5 + 1e-6) / q:.{nd}f}"


def pct_range(v):
    return f"{pct(np.median(v))} [{pct(v.min())}, {pct(v.max())}]"


def var_fmt(v):
    return f"{v:.2f}" if v >= 0.995 else f"{v:.3f}"


def write(name, text):
    open(os.path.join(OUT, name), "w").write(text)
    print(f"\n===== {name} =====\n{text}")


main = load("main.json")
ref = sel(main, "cd_cos")[0]
real_nz, real_var = np.array(ref["real_nz_per_dim"]), np.array(ref["real_var_per_dim"])
order = np.argsort(real_nz)  # sparsest first
sparse2, sparse3 = order[:2], order[:3]

# ---------------- per-dimension table ----------------
nz = {n: 100 * med(sel(main, a), "nz_per_dim") for n, a in MODELS}
var = {n: med(sel(main, a), "var_per_dim") for n, a in MODELS}
lines = []
for rank, d in enumerate(order):   # "Dim k" is the k-th sparsest dimension
    closest = min(var, key=lambda n: abs(np.log(max(var[n][d], 1e-12) / real_var[d])))
    cells = [f"Dim {rank}", pct(100 * real_nz[d])] + [pct(nz[n][d]) for n, _ in MODELS] + [var_fmt(real_var[d])]
    cells += [("\\textbf{%s}" if n == closest else "%s") % var_fmt(var[n][d]) for n, _ in MODELS]
    lines.append("        " + " & ".join(cells) + " \\\\")
write("per_dim.tex", "\n".join(lines) + "\n")

# ---------------- summary table ----------------
lines = []
for name, arm in [("Ground truth", "floor")] + MODELS:
    R = sel(main, arm)
    npar = R[0].get("n_params")
    cells = [name, f"{npar:,}".replace(",", "{,}") if npar else "--",
             med_range(1e3 * col(R, "mmd"), "{:.2f}"), med_range(col(R, "swd"), "{:.2f}"), med_range(col(R, "marg_w1"), "{:.3f}"),
             pct_range(100 * col(R, "zero_frac"))]
    lines.append("        " + " & ".join(cells) + " \\\\")
write("summary.tex", "\n".join(lines) + "\n")

# ---------------- numbers quoted in the text ----------------
print("===== main-text setting =====")
for key in ("mmd", "swd", "marg_w1"):   # in how many runs CountsDiff has the lowest value among the three models
    v = np.array([col(sel(main, a), key) for _, a in MODELS])
    print(f"CountsDiff lowest {key} in {(v.argmin(0) == 0).sum()} of {v.shape[1]} runs")
print("Gaussian: all-zero dimensions per run", col(sel(main, "g_lin_eps_raw"), "n_dims_all_zero").astype(int),
      "| max count per run", col(sel(main, "g_lin_eps_raw"), "max_count").astype(int))
for name, arm in MODELS + [("Masked, hidden width 48", "masked"), ("CountsDiff, Blackout schedule", "cd_bo")]:
    R = sel(main, arm)
    ratio = med(R, "var_per_dim") / real_var
    print(f"{name:30s} {R[0]['n_params']:6d} parameters | variance / real variance per dimension: {ratio.min():.2f} to {ratio.max():.3g}"
          f" | non-zero % in the three sparsest dims {' / '.join(pct(v) for v in 100 * med(R, 'nz_per_dim')[sparse3])}"
          f" | joint MMD x1e3 {np.median(1e3 * col(R, 'mmd')):.2f} | marginal W1 {np.median(col(R, 'marg_w1')):.3f}")

print("\n===== longer training, larger networks (figure toy_capacity.pdf) =====")
small20k, large = load("small_20k.json"), load("large.json")
for cap, steps, rows in [("small", 4000, main), ("small", 20000, small20k), ("large", 4000, large), ("large", 20000, large)]:
    G, M, C = sel(rows, "g_lin_eps_raw", cap, steps), sel(rows, "masked_pm", cap, steps), sel(rows, "cd_cos", cap, steps)
    m_ratio, c_ratio = med(M, "var_per_dim") / real_var, med(C, "var_per_dim") / real_var
    print(f"{cap:5s} {steps:6d} steps, {len(G)} runs, {C[0]['n_params']} parameters (masked {M[0]['n_params']}, hidden width {M[0]['hidden']}): "
          f"Gaussian non-zero % in the three sparsest dims {' / '.join(pct(v) for v in 100 * med(G, 'nz_per_dim')[sparse3])}, "
          f"all-zero dims per run {col(G, 'n_dims_all_zero').astype(int)} | masked variance ratio {m_ratio.min():.2f} to {m_ratio.max():.3g}"
          f" | CountsDiff variance ratio {c_ratio.min():.2f} to {c_ratio.max():.3g}")

print("\n===== other numbers of sampling steps =====")
for T, rows in [(50, load("steps_50.json")), (200, main), (1000, load("steps_1000.json"))]:
    G, M = sel(rows, "g_lin_eps_raw"), sel(rows, "masked_pm")
    print(f"T = {T:4d}: Gaussian non-zero % in the three sparsest dims {' / '.join(pct(v) for v in 100 * med(G, 'nz_per_dim')[sparse3])}, "
          f"all-zero dims per run {col(G, 'n_dims_all_zero').astype(int)} | masked variance ratio in the two sparsest dims "
          f"{' / '.join(f'{v:.1f}' for v in (med(M, 'var_per_dim') / real_var)[sparse2])}")

# ---------------- numbers computed from the samples saved by the notebook ----------------
samples_path = os.path.join(HERE, "..", "simulated_data_figures", "samples.npz")
if os.path.exists(samples_path):
    from scipy.stats import spearmanr

    S = np.load(samples_path)
    real = S["real"]
    limit = np.maximum(4, 2 * real.max(0))   # outlier: a count above 4 and above twice the largest held-out count of its dimension

    def spearman(X):
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore")   # a dimension generated as all zeros has no correlation
            C = spearmanr(X).correlation
        return np.nanmean(C[~np.eye(C.shape[0], dtype=bool)])

    print("\n===== from the samples of simulated_data_revised.ipynb =====")
    print(f"held-out data: mean pairwise Spearman correlation {spearman(real):.2f}")
    for name in ("Ground truth", "CountsDiff", "Gaussian", "Masked"):
        runs = S[name]   # [runs, samples, dimensions]
        n_out, n_all = int(sum((X > limit).any(1).sum() for X in runs)), runs.shape[0] * runs.shape[1]
        print(f"{name:12s} samples with at least one outlier: {n_out} of {n_all} ({pct(100 * n_out / n_all)}%)"
              f" | mean pairwise Spearman correlation, median over runs: {np.median([spearman(X) for X in runs]):.2f}")
