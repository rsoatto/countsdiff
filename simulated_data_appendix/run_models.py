"""Simulated-counts experiment at other network sizes, training lengths and numbers of sampling steps.

simulated_data_revised.ipynb is the experiment itself: it trains and samples CountsDiff, Gaussian diffusion and masked
diffusion at the main-text setting (one hidden layer of 48 units, 4000 gradient steps, 200 sampling steps) and writes
five of the six figures and both tables. This script reruns the same three models at the other settings of the appendix:

  python run_models.py --out results/main.json --extras                                     # main-text setting
  python run_models.py --out results/small_20k.json --steps 20000 --seeds 3                 # longer training
  python run_models.py --out results/large.json --caps large --steps 4000 20000 --seeds 3   # larger network
  python run_models.py --out results/steps_50.json --T 50                                   # fewer sampling steps
  python run_models.py --out results/steps_1000.json --T 1000                               # more sampling steps

At the main-text setting it generates the same samples as the notebook, run for run (same seeds, same random draws).
capacity_figure.py and paper_tables.py read the result files.

Models (the "arm" of a result row)
  g_lin_eps_raw  Gaussian diffusion: DDPM (Ho et al. 2020) on log1p counts, eps-prediction, linear betas rescaled to
                 T steps (Nichol & Dhariwal 2021), ancestral sampling, no clipping
  cd_cos         CountsDiff: cosine p-schedule in training and sampling, stochastic rounding, zero attrition
  masked_pm      masked diffusion (absorbing D3PM); hidden width chosen so that its parameter count is the closest
                 to that of the other two models
  floor          a fresh sample from the data distribution: the values a perfect model would reach
with --extras
  masked         masked diffusion with the same hidden width as the other two models
  cd_bo          CountsDiff with the Blackout schedule in training and sampling

Network sizes: small = 1 hidden layer of 48 units, large = 3 hidden layers of 256 units.

The data generator, the CountsDiff and masked-diffusion training and sampling code and the metrics are the cells of
simulated_data.ipynb, executed here rather than retyped. The networks (time embedding added before each nonlinearity)
and the Gaussian diffusion are defined below, as in simulated_data_revised.ipynb.
"""
import argparse, json, math, os, random, time

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import wasserstein_distance

CAPS = {"small": dict(hidden=48, layers=1, lr=2e-3), "large": dict(hidden=256, layers=3, lr=5e-4)}

p = argparse.ArgumentParser()
p.add_argument("--out", required=True, help="result file (.json)")
p.add_argument("--seeds", type=int, default=5, help="training runs per model")
p.add_argument("--steps", type=int, nargs="+", default=[4000], help="gradient steps")
p.add_argument("--caps", nargs="+", default=["small"], choices=list(CAPS), help="network sizes")
p.add_argument("--T", type=int, default=200, help="sampling steps, the same for all three models")
p.add_argument("--extras", action="store_true",
               help="at 1 layer of 48 units and 4000 steps, also run masked diffusion at hidden width 48 and CountsDiff with the Blackout schedule")
args = p.parse_args()
N_SAMPLES = 4000

HERE = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(os.path.join(HERE, "..", "simulated_data.ipynb")))
device = torch.device("cuda")
ns = dict(__name__="nbexec", math=math, random=random, os=os, np=np, torch=torch, nn=nn, F=F,
          DataLoader=DataLoader, TensorDataset=TensorDataset, wasserstein_distance=wasserstein_distance,
          device=device, time=time)


def cell_src(i):
    return "".join(nb["cells"][i]["source"])


def run_src(src, name):
    exec(compile(src, name, "exec"), ns)


# ---------------- data: the notebook's generator cell, with means spread over three decades instead of two ----------------
src = cell_src(5)
old, new = "mu_min, mu_max = 0.05, 5.0", "mu_min, mu_max = 0.005, 5.0"
assert src.count(old) == 1, old
run_src(src.replace(old, new), "<cell 5>")
for i in (10, 13, 17, 21, 22, 24):   # time embedding, schedules, CountsDiff and masked-diffusion training and sampling
    run_src(cell_src(i), f"<cell {i}>")
run_src(cell_src(29).split("# ==========================================\n# 2. Main Plotting Function")[0], "<cell 29>")   # metrics

D = ns["D"]
train_loader, val_loader, X_train = ns["train_loader"], ns["val_loader"], ns["X_train"]
real = val_loader.dataset.tensors[0].cpu().numpy().astype(np.float64)   # held-out samples: every comparison is against these
TRAIN_MAX = int(X_train.max())
K = TRAIN_MAX + 1  # masked-diffusion vocabulary: one state per count value seen in training


def offdiag_corr(S):
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(S.T)
    return float(np.nanmean(C[~np.eye(C.shape[0], dtype=bool)]))


print(f"D={D} N_train={X_train.shape[0]} train max={TRAIN_MAX} held-out max={int(real.max())} "
      f"zero frac={(real == 0).mean():.3f} mean={real.mean():.3f} offdiag corr={offdiag_corr(real):.3f}")


# ---------------- networks: time embedding added before each nonlinearity ----------------
N_LAYERS = 1   # set per network size in the main loop


class TimeMLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, time_dim=64, n_layers=1):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.layers = nn.ModuleList([nn.Linear(in_dim if i == 0 else hidden, hidden) for i in range(N_LAYERS)])
        self.proj = nn.Linear(hidden, out_dim)
        self.time_dim = time_dim

    def forward(self, x, t):
        th = self.time_mlp(ns["sinusoidal_time_embedding"](t, self.time_dim))
        h = x
        for lin in self.layers:
            h = F.silu(lin(h) + th)
        return self.proj(h)


class CategoricalTimeMLP(nn.Module):
    def __init__(self, num_classes_in, in_dim, hidden, out_dim, time_dim=64, num_classes_out=None, embed_dim=64, n_layers=1):
        super().__init__()
        self.embedding = nn.Embedding(num_classes_in, embed_dim)
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.layers = nn.ModuleList([nn.Linear(in_dim * embed_dim if i == 0 else hidden, hidden) for i in range(N_LAYERS)])
        self.num_classes_out = num_classes_in if num_classes_out is None else num_classes_out
        self.proj = nn.Linear(hidden, self.num_classes_out * out_dim)
        self.time_dim, self.n_dims = time_dim, in_dim

    def forward(self, x, t):
        th = self.time_mlp(ns["sinusoidal_time_embedding"](t, self.time_dim))
        h = self.embedding(x.long()).view(x.shape[0], -1)
        for lin in self.layers:
            h = F.silu(lin(h) + th)
        return self.proj(h).view(x.shape[0], self.n_dims, self.num_classes_out)


ns["TimeMLP"], ns["CategoricalTimeMLP"] = TimeMLP, CategoricalTimeMLP   # the notebook's training functions build these
MASKED_EMBED = 16


def n_params(m):
    return sum(q.numel() for q in m.parameters())


def masked_n_params(h):
    """Parameter count of the masked-diffusion network at hidden width h (checked against the built model below)."""
    emb = (K + 1) * MASKED_EMBED
    time_mlp = (64 * h + h) + (h * h + h)
    layers = (D * MASKED_EMBED * h + h) + (N_LAYERS - 1) * (h * h + h)
    proj = h * K * D + K * D
    return emb + time_mlp + layers + proj


def matched_masked_hidden(target):
    """Hidden width whose masked-diffusion network has the parameter count closest to `target`."""
    h = min(range(1, 2049), key=lambda w: abs(masked_n_params(w) - target))
    built = n_params(CategoricalTimeMLP(K + 1, D, h, D, embed_dim=MASKED_EMBED, num_classes_out=K))
    assert built == masked_n_params(h), (built, masked_n_params(h))
    return h


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ---------------- Gaussian diffusion ----------------
def make_alpha_bar(T):
    """Linear schedule of Ho et al. (2020), defined for 1000 steps; betas rescaled by 1000 / T as in Nichol & Dhariwal (2021)."""
    betas = torch.linspace(1e-4 * 1000 / T, 0.02 * 1000 / T, T, dtype=torch.float64)
    return torch.cumprod(1 - betas, 0).float().to(device)


def train_gauss(hidden, lr, n_steps, T):
    alpha_bar = make_alpha_bar(T)
    model = TimeMLP(D, hidden, D).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    it = iter(train_loader)
    for _ in range(n_steps):
        try:
            (x,) = next(it)
        except StopIteration:
            it = iter(train_loader)
            (x,) = next(it)
        y0 = torch.log1p(x.to(device).float())
        B = y0.shape[0]
        t_int = torch.randint(1, T + 1, (B,), device=device)
        at = alpha_bar[t_int - 1].view(B, 1)
        eps = torch.randn_like(y0)
        xt = at.sqrt() * y0 + (1 - at).sqrt() * eps
        loss = F.mse_loss(model(xt, t_int.float() / T), eps)
        opt.zero_grad(); loss.backward(); opt.step()
    return model.eval(), alpha_bar


@torch.no_grad()
def sample_gauss(model, alpha_bar, n):
    """DDPM ancestral sampling with the posterior variance (Ho et al., Algorithm 2). No clipping."""
    T = alpha_bar.shape[0]
    x = torch.randn(n, D, device=device)
    one = torch.tensor(1.0, device=device)
    for ti in range(T, 0, -1):
        out = model(x, torch.full((n,), float(ti) / T, device=device))
        ab = alpha_bar[ti - 1]
        ab_prev = alpha_bar[ti - 2] if ti > 1 else one
        alpha_t = ab / ab_prev
        beta_t = 1 - alpha_t
        mean = (x - beta_t / (1 - ab).sqrt() * out) / alpha_t.sqrt()
        x = mean + (beta_t * (1 - ab_prev) / (1 - ab)).sqrt() * torch.randn_like(x) if ti > 1 else mean
    return torch.expm1(x.double()).clamp(min=0.0).round().cpu().numpy()


# ---------------- CountsDiff and masked diffusion: notebook code ----------------
quiet = dict(log_every=10**9, checkpoint_dir=None, eval_every=0)
_cos, _bo = ns["cosine_p_scheduler"], ns["blackout_p_scheduler"]


def train_cd(schedule, hidden, lr, n_steps):
    ns["blackout_p_scheduler"] = _cos if schedule == "cos" else _bo  # the name corrupt_binomial reads
    try:
        model, _ = ns["train_countsdiff_with_eval"](train_loader, val_loader, D=D, hidden=hidden, lr=lr, n_steps=n_steps,
                                                    sample_steps=50, n_gen_eval=2000, **quiet)
    finally:
        ns["blackout_p_scheduler"] = _bo
    return model


def sample_cd(model, schedule, T):
    ns["cosine_p_scheduler"] = _cos if schedule == "cos" else _bo  # the name sample_countsdiff reads
    try:
        return ns["sample_countsdiff"](model, n_samples=N_SAMPLES, n_steps=T, D=D, clamp_max=max(1000, 100 * TRAIN_MAX),
                                       method="stochastic", eta_rescale=0.0).numpy().astype(np.float64)   # zero attrition
    finally:
        ns["cosine_p_scheduler"] = _cos


# The notebook's training loop logs a validation loss at step 1. A validation count above the training
# maximum has no class in the vocabulary, so that logging call gets a clamped copy. Scoring uses `real`.
val_loader_masked = DataLoader(TensorDataset(val_loader.dataset.tensors[0].clamp(max=K - 1)), batch_size=256)


def train_masked(hidden, lr, n_steps, T):
    model, betas, abar, _ = ns["train_absorbing_d3pm_with_eval"](train_loader, val_loader_masked, D=D, num_states=K, hidden=hidden,
                                                                 embed_dim=MASKED_EMBED, lr=lr, T=T, n_steps=n_steps, **quiet)
    return model, betas, abar


def sample_masked(model, betas, abar):
    chunk = max(50, min(N_SAMPLES, int(4e7 / (D * K))))
    out = []
    while sum(len(o) for o in out) < N_SAMPLES:
        n = min(chunk, N_SAMPLES - sum(len(o) for o in out))
        out.append(ns["sample_absorbing_d3pm"](model, betas, abar, betas.shape[0], K, K, n, D).numpy())
    return np.concatenate(out).astype(np.float64)


# ---------------- metrics ----------------
def metrics(S):
    S = np.asarray(S, dtype=np.float64)
    bad = ~np.isfinite(S).all(1) | (np.abs(np.nan_to_num(S, nan=0.0, posinf=1e300, neginf=-1e300)).max(1) > 1e12)
    out = dict(frac_bad_rows=float(bad.mean()))   # rows with a non-finite value are dropped (there are none in the reported runs)
    S = S[~bad]
    if len(S) < 100:
        return out
    real_n = real[:len(S)]  # the notebook's sliced Wasserstein needs equal sample sizes
    out.update(
        mean_ratio=float((S.mean(0) / np.maximum(real.mean(0), 1e-12)).mean()),
        zero_frac=float((S == 0).mean()), real_zero_frac=float((real == 0).mean()),
        max_count=float(S.max()), real_max=float(real.max()), train_max=float(TRAIN_MAX),
        mmd=float(ns["_joint_mmd"](real, S)),
        swd=float(ns["sliced_wasserstein"](real_n.astype(np.float32), S.astype(np.float32), num_projections=500)),
        marg_w1=float(np.mean([wasserstein_distance(real[:, d], S[:, d]) for d in range(D)])),
        offdiag_corr=offdiag_corr(S), real_offdiag_corr=offdiag_corr(real),
        nz_per_dim=[float(v) for v in (S > 0).mean(0)], real_nz_per_dim=[float(v) for v in (real > 0).mean(0)],
        var_per_dim=[float(v) for v in S.var(0)], real_var_per_dim=[float(v) for v in real.var(0)],
        n_dims_all_zero=int(((S > 0).sum(0) == 0).sum()),
    )
    return out


results = []


def record(cap, n_steps, seed, arm, S, model=None, hidden=None):
    seed_all(3000 + seed)  # fixes the random projections in SWD
    m = metrics(S)
    if model is not None:
        m["n_params"] = n_params(model)
    if hidden is not None:
        m["hidden"] = hidden
    results.append(dict(cap=cap, n_steps=n_steps, T=args.T, seed=seed, arm=arm, **m))
    g = lambda k: m.get(k, float("nan"))
    print(f"  {cap} steps {n_steps} T {args.T} seed {seed} {arm:14s} zero={g('zero_frac'):.3f} max={g('max_count'):.4g} "
          f"mmd={g('mmd'):.4f} swd={g('swd'):.3f} w1={g('marg_w1'):.3f} all-zero dims={g('n_dims_all_zero')}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(results, open(args.out, "w"))


# Every model is trained with seed 1000 + run and sampled with seed 2000 + run, as in the notebook.
t0 = time.time()
for cap in args.caps:
    hidden, N_LAYERS, lr = CAPS[cap]["hidden"], CAPS[cap]["layers"], CAPS[cap]["lr"]
    for n_steps in args.steps:
        for seed in range(args.seeds):
            print(f"== {cap} steps {n_steps} seed {seed} ({time.time() - t0:.0f}s) ==", flush=True)
            seed_all(5000 + seed)
            sf = ns["make_size_factors"](N_SAMPLES, ns["size_factor_sigma"], device=device)
            record(cap, n_steps, seed, "floor", ns["sample_nb_mu_theta"](N_SAMPLES, ns["mu"], ns["theta"], sf, device=device).cpu().numpy())

            seed_all(1000 + seed)
            model, ab = train_gauss(hidden, lr, n_steps, args.T)
            seed_all(2000 + seed)
            record(cap, n_steps, seed, "g_lin_eps_raw", sample_gauss(model, ab, N_SAMPLES), model, hidden)

            seed_all(1000 + seed)
            model = train_cd("cos", hidden, lr, n_steps)
            seed_all(2000 + seed)
            record(cap, n_steps, seed, "cd_cos", sample_cd(model, "cos", args.T), model, hidden)

            h_pm = matched_masked_hidden(n_params(TimeMLP(D, hidden, D)))
            seed_all(1000 + seed)
            model, betas, abar = train_masked(h_pm, lr, n_steps, args.T)
            seed_all(2000 + seed)
            record(cap, n_steps, seed, "masked_pm", sample_masked(model, betas, abar), model, h_pm)

            if args.extras and cap == "small" and n_steps == 4000:
                seed_all(1000 + seed)
                model, betas, abar = train_masked(hidden, lr, n_steps, args.T)
                seed_all(2000 + seed)
                record(cap, n_steps, seed, "masked", sample_masked(model, betas, abar), model, hidden)

                seed_all(1000 + seed)
                model = train_cd("bo", hidden, lr, n_steps)
                seed_all(2000 + seed)
                record(cap, n_steps, seed, "cd_bo", sample_cd(model, "bo", args.T), model, hidden)

print(f"done in {time.time() - t0:.0f}s")
