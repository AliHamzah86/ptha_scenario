"""
PTHA Scenario Reduction — Physics-Wired (CSZ)
---------------------------------------------
- Reads CSZ subfault geometry and KL basis (or generates one on the fly) to build
  physically consistent slip realizations
- Optional scenario generator creates a fresh ensemble of KL coefficients directly
  from geometry/correlation lengths before reduction
- Runs KMeans, KMedoids (sklearn-extra), and Hybrid refinement
- Produces Q1 figures (PCA, polar, coverage, elbow, KDEs, energy-probability)
- Generates GeoClaw Okada .tt3 files for representatives (Hybrid + K-Medoids)
- Saves reduced tables, deformation proxies, and text summary

New in this modified version:
  * ``--generate-scenarios`` (and related arguments) will synthesise a KL catalogue
    using geometry-only statistics, write it to CSV, and feed it through the
    reduction pipeline while still producing every legacy output (figures, .tt3,
    summaries, etc.).

Usage examples:
  python PTHA_CSZ_Physics_Wired_modified.py --input CSZe01.csv --geom CSZ_geometry.csv \
      --modes KL_modes.npy --mean KL_mean.npy --k 20 --hybrid_max 20 --kl_use 10

  python PTHA_CSZ_Physics_Wired_modified.py --geom CSZ_geometry.csv \
      --generate-scenarios --scenario-count 2000 --k 25 --outdir runs/h1

Requires: numpy, pandas, matplotlib, scikit-learn, scikit-learn-extra (optional),
          clawpack.geoclaw (optional for deformation / generation)
"""

import os
import sys
import math
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Optional KMedoids
try:
    from sklearn_extra.cluster import KMedoids

    HAVE_SKLEARN_EXTRA = True
except Exception:
    HAVE_SKLEARN_EXTRA = False
    warnings.warn(
        "scikit-learn-extra not found. Using a simple fallback KMedoids (unweighted)."
    )

# Optional GeoClaw
try:
    from clawpack.geoclaw import dtopotools

    HAVE_GEOCLAW = True
except Exception:
    HAVE_GEOCLAW = False
    warnings.warn("GeoClaw not found. Deformation, .tt3 export, and scenario generation will be skipped.")

# Optional KL2d_figures helpers
HAVE_KL2D = False
try:
    import KL2d_figures as kl2d

    HAVE_KL2D = True
except Exception:
    HAVE_KL2D = False

mpl.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.alpha": 0.4,
    }
)

# ----------------- helpers -----------------
def pairwise_dist(X, Y):
    X2 = np.sum(X ** 2, axis=1, keepdims=True)
    Y2 = np.sum(Y ** 2, axis=1, keepdims=True).T
    return np.sqrt(np.maximum(X2 + Y2 - 2 * X @ Y.T, 0.0))


def elbow_index(y):
    x = np.arange(len(y))
    x0, y0 = x[0], y[0]
    x1, y1 = x[-1], y[-1]
    denom = math.hypot(x1 - x0, y1 - y0)
    if denom == 0:
        return 0
    d = np.abs((y1 - y0) * x - (x1 - x0) * y + x1 * y0 - y1 * x0) / denom
    return int(np.argmax(d))


def kmedoids_fallback(X, n_clusters, max_iter=100, seed=42):
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    centers = [rng.integers(N)]
    dmin = pairwise_dist(X, X[centers]).min(axis=1)
    for _ in range(1, n_clusters):
        prob = dmin / (dmin.sum() + 1e-12)
        centers.append(rng.choice(N, p=prob))
        dmin = np.minimum(dmin, pairwise_dist(X, X[centers[-1:]]).ravel())
    centers = np.array(centers, dtype=int)
    for _ in range(max_iter):
        D = pairwise_dist(X, X[centers])
        labels = D.argmin(axis=1)
        changed = False
        for j in range(n_clusters):
            idx = np.where(labels == j)[0]
            if idx.size == 0:
                continue
            subD = pairwise_dist(X[idx], X[idx])
            costs = subD.sum(axis=1)
            best = idx[np.argmin(costs)]
            if best != centers[j]:
                centers[j] = best
                changed = True
        if not changed:
            break
    D = pairwise_dist(X, X[centers])
    labels = D.argmin(axis=1)
    return centers, labels


def hybrid_refine(X, initial_indices, max_k=None, threshold=None):
    S = list(initial_indices)
    D = pairwise_dist(X, X[S])
    dmin = D.min(axis=1)
    history = [dmin.max()]
    while True:
        if threshold is not None and dmin.max() <= threshold:
            break
        if max_k is not None and len(S) >= max_k:
            break
        i = int(np.argmax(dmin))
        S.append(i)
        dmin = np.minimum(dmin, pairwise_dist(X, X[[i]]).ravel())
        history.append(dmin.max())
    return np.array(S), dmin, history


def silverman_bandwidth(x):
    x = np.asarray(x).ravel()
    n = len(x)
    std = np.std(x, ddof=1) if n > 1 else 1.0
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    sigma = min(std, iqr / 1.349) if iqr > 0 else std
    return 1.06 * sigma * (n ** (-1 / 5)) if n > 1 else 1.0


def kde_1d(x, grid=None, bandwidth=None):
    x = np.asarray(x).ravel()
    if grid is None:
        xmin, xmax = np.min(x), np.max(x)
        pad = 0.1 * (xmax - xmin + 1e-12)
        grid = np.linspace(xmin - pad, xmax + pad, 200)
    if bandwidth is None:
        bandwidth = silverman_bandwidth(x)
    diffs = (grid[None, :] - x[:, None]) / bandwidth
    K = np.exp(-0.5 * diffs ** 2) / (np.sqrt(2 * np.pi) * bandwidth)
    return grid, K.mean(axis=0)


# ----------------- geometry / KL helpers -----------------
def load_geometry(geom_csv):
    g = pd.read_csv(geom_csv)
    required = ["lon", "lat", "depth", "length", "width", "strike", "dip", "rake"]
    missing = [c for c in required if c not in g.columns]
    if missing:
        raise ValueError(f"Geometry CSV missing columns: {missing}")
    return g[required].to_numpy(dtype=float)


def setup_fault_for_generation(geom_file):
    if not HAVE_GEOCLAW:
        raise RuntimeError("GeoClaw is required for scenario generation from geometry.")
    column_map = {
        "longitude": 1,
        "latitude": 2,
        "depth": 3,
        "strike": 4,
        "length": 5,
        "width": 6,
        "dip": 7,
    }
    defaults = {"rake": 90, "slip": 1.0}
    coordinate_specification = "top center"
    input_units = {"slip": "m", "depth": "km", "length": "km", "width": "km"}
    rupture_type = "static"
    skiprows = 1
    delimiter = ","

    fault = dtopotools.Fault()
    fault.read(
        geom_file,
        column_map,
        coordinate_specification,
        rupture_type,
        skiprows,
        delimiter,
        input_units,
        defaults,
    )
    return fault


def compute_subfault_distances(fault):
    n = len(fault.subfaults)
    lon = np.array([sf.longitude for sf in fault.subfaults])
    lat = np.array([sf.latitude for sf in fault.subfaults])
    depth = np.array([sf.depth for sf in fault.subfaults])
    strikes = np.array([sf.strike for sf in fault.subfaults])

    deg2m_lat = 111e3
    deg2m_lon = deg2m_lat * np.cos(np.deg2rad(42.0))

    Dx = (lon[:, None] - lon[None, :]) * deg2m_lon
    Dy = (lat[:, None] - lat[None, :]) * deg2m_lat
    Dz = depth[:, None] - depth[None, :]

    D = np.sqrt(Dx ** 2 + Dy ** 2 + Dz ** 2)

    th = np.deg2rad(strikes)
    ex = np.sin(th)
    ey = np.cos(th)

    EX = (ex[:, None] + ex[None, :]) / 2.0
    EY = (ey[:, None] + ey[None, :]) / 2.0
    norm = np.sqrt(EX ** 2 + EY ** 2) + 1e-12
    EX /= norm
    EY /= norm

    Dstrike = np.abs(Dx * EX + Dy * EY)
    Ddip = np.abs(Dx * (-EY) + Dy * EX)
    Dstrike = np.minimum(Dstrike, D)
    Ddip = np.minimum(Ddip, D)
    return D, Dstrike, Ddip


def compute_correlation_matrix(Dstrike, Ddip, Lstrike, Ldip):
    r = np.sqrt((Dstrike / Lstrike) ** 2 + (Ddip / Ldip) ** 2)
    return np.exp(-r)


def compute_mean_slip(fault, Mw_desired=9.0, rigidity=None):
    lengths = np.array([sf.length for sf in fault.subfaults])
    widths = np.array([sf.width for sf in fault.subfaults])
    areas = lengths * widths
    total_area = np.sum(areas)

    mu = rigidity
    if mu is None:
        mu = getattr(fault.subfaults[0], "mu", 3.0e10)

    Mo_desired = 10.0 ** (1.5 * Mw_desired + 9.05)
    mean_slip = Mo_desired / (mu * total_area)
    return float(mean_slip)


def compute_cover_tau(X, k_min=5, k_max=50):
    distortions = []
    K = range(k_min, k_max + 1)
    for k in K:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
        kmeans.fit(X)
        distortions.append(kmeans.inertia_)

    x = np.array(K, dtype=float)
    y = np.array(distortions, dtype=float)
    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-12)

    dx = np.gradient(x_norm)
    dy = np.gradient(y_norm)
    d2y = np.gradient(dy)
    curvature = np.abs(d2y) / (1 + dy ** 2) ** 1.5

    elbow_idx = np.argmax(curvature) + k_min
    cover_tau = np.sqrt(distortions[elbow_idx - k_min] / len(X))
    return float(cover_tau)


def generate_scenarios_from_geometry(
    geom_csv,
    n_scenarios,
    n_modes,
    seed,
    Lstrike,
    Ldip,
    Mw_desired,
    alpha,
    kl_use_hint=None,
):
    fault = setup_fault_for_generation(geom_csv)
    D, Dstrike, Ddip = compute_subfault_distances(fault)
    C = compute_correlation_matrix(Dstrike, Ddip, Lstrike, Ldip)
    mean_slip_value = compute_mean_slip(fault, Mw_desired=Mw_desired)

    Cov = (alpha * mean_slip_value) ** 2 * C
    lam, V = np.linalg.eigh(Cov)
    idx = np.argsort(lam)[::-1]
    lam = lam[idx]
    V = V[:, idx]

    if n_modes is None or n_modes <= 0:
        n_modes = min(20, len(lam))
    n_modes = int(min(n_modes, len(lam)))
    max_required = max(n_modes, kl_use_hint or 0)
    modes_matrix = V[:, : max_required if max_required > 0 else n_modes]

    sqrt_lam = np.sqrt(np.clip(lam[:n_modes], 0.0, None))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_scenarios, n_modes))
    coeffs = z * sqrt_lam

    weights = np.exp(-0.5 * np.sum(z ** 2, axis=1))
    weights /= weights.sum()

    df = pd.DataFrame(
        coeffs,
        columns=[f"KL_mode_{i+1}" for i in range(n_modes)],
    )
    df["weight"] = weights

    cover_tau = compute_cover_tau(coeffs) if coeffs.shape[0] > 5 else None
    mean_vector = np.full(len(fault.subfaults), mean_slip_value, dtype=float)
    return {
        "df": df,
        "coefficients": coeffs,
        "weights": weights,
        "modes": modes_matrix,
        "mean": mean_vector,
        "cover_tau": cover_tau,
        "eigenvalues": lam[:n_modes],
        "alpha": alpha,
        "mean_slip": mean_slip_value,
        "Lstrike": Lstrike,
        "Ldip": Ldip,
        "Mw": Mw_desired,
    }


# ----------------- deformation helpers -----------------
def build_slip_vector(a, modes, mean, kl_use):
    Φ = modes[:, :kl_use] if kl_use is not None else modes
    ak = a[: Φ.shape[1]]
    slip = mean + Φ @ ak
    slip = np.maximum(slip, 0.0)
    return slip


def subfaults_from_slip(geom_arr, slip):
    if not HAVE_GEOCLAW:
        return None
    subs = []
    for (lon, lat, depth, length, width, strike, dip, rake), s in zip(geom_arr, slip):
        sf = dtopotools.SubFault()
        sf.longitude = float(lon)
        sf.latitude = float(lat)
        sf.depth = float(depth)
        sf.length = float(length)
        sf.width = float(width)
        sf.strike = float(strike)
        sf.dip = float(dip)
        sf.rake = float(rake)
        sf.slip = float(s)
        subs.append(sf)
    return subs


def compute_okada(subfaults, domain):
    if (not HAVE_GEOCLAW) or (subfaults is None):
        return None
    sfs = dtopotools.SubFaults()
    for s in subfaults:
        sfs.append(s)
    fault = dtopotools.Fault()
    fault.subfaults = sfs
    x = np.linspace(domain["xmin"], domain["xmax"], domain["nx"])
    y = np.linspace(domain["ymin"], domain["ymax"], domain["ny"])
    return fault.create_dtopography(x=x, y=y, times=[0.0])


def deformation_proxies(dZ, thresh=0.01):
    eta = dZ[0] if dZ.ndim == 3 else dZ
    mx = float(np.nanmax(eta))
    mn = float(np.nanmin(eta))
    l2 = float(np.sqrt(np.nanmean(eta ** 2)))
    l1 = float(np.nanmean(np.abs(eta)))
    area = float(np.mean(np.abs(eta) > thresh))
    return dict(max_uplift=mx, max_subsidence=mn, l2=l2, l1=l1, area_frac=area)


def write_tt3(dtopo, out_path):
    if dtopo is None:
        return False
    dtopo.write(str(out_path), dtopo_type=3)
    return True


# ----------------- main -----------------
def main():
    ap = argparse.ArgumentParser(
        description="Physics-wired PTHA reduction with optional KL scenario generation."
    )
    ap.add_argument("--input", type=str, default="CSZe01.csv", help="Scenario CSV with KL coefficients (rows) and optional 'weight' column.")
    ap.add_argument("--geom", type=str, default="CSZ_geometry.csv", help="Subfault geometry CSV.")
    ap.add_argument("--modes", type=str, default="KL_modes.npy", help="KL mode matrix (Nsub x Nmode).")
    ap.add_argument("--mean", type=str, default="KL_mean.npy", help="KL mean vector (Nsub,).")
    ap.add_argument("--kl_use", type=int, default=10, help="Number of KL modes to use from the basis.")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--hybrid_max", type=int, default=20)
    ap.add_argument("--cover_tau", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="outputs")
    ap.add_argument("--xmin", type=float, default=-2e5)
    ap.add_argument("--xmax", type=float, default=2e5)
    ap.add_argument("--ymin", type=float, default=-2e5)
    ap.add_argument("--ymax", type=float, default=2e5)
    ap.add_argument("--nx", type=int, default=201)
    ap.add_argument("--ny", type=int, default=201)

    # Scenario generation options
    ap.add_argument(
        "--generate-scenarios",
        action="store_true",
        help="Generate a KL scenario ensemble from geometry before reduction.",
    )
    ap.add_argument(
        "--scenario-count",
        type=int,
        default=0,
        help="Number of scenarios to sample when generating (default 0 -> uses existing input).",
    )
    ap.add_argument(
        "--scenario-modes",
        type=int,
        default=None,
        help="Number of KL modes for generated scenarios (default: min(20, Nsub)).",
    )
    ap.add_argument(
        "--scenario-output",
        type=str,
        default=None,
        help="Path to write generated scenario CSV (default: <outdir>/generated_scenarios.csv).",
    )
    ap.add_argument(
        "--scenario-lstrike",
        type=float,
        default=400e3,
        help="Correlation length along strike (m) for scenario generation.",
    )
    ap.add_argument(
        "--scenario-ldip",
        type=float,
        default=40e3,
        help="Correlation length down dip (m) for scenario generation.",
    )
    ap.add_argument(
        "--scenario-mw",
        type=float,
        default=9.0,
        help="Target moment magnitude for scenario generation mean slip.",
    )
    ap.add_argument(
        "--scenario-alpha",
        type=float,
        default=0.5,
        help="Fraction of mean slip used as standard deviation in covariance (alpha).",
    )
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    OUT = Path(args.outdir)
    FIG = OUT / "figures"
    DTP = OUT / "dtopo"
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    DTP.mkdir(parents=True, exist_ok=True)

    scenario_data = None
    generated_info = None

    # Scenario generation (optional)
    if args.generate_scenarios or args.scenario_count > 0:
        if not HAVE_GEOCLAW:
            raise RuntimeError(
                "GeoClaw is required for --generate-scenarios. Install clawpack.geoclaw or remove the flag."
            )
        n_scenarios = args.scenario_count if args.scenario_count > 0 else 1000
        scenario_csv_path = (
            Path(args.scenario_output)
            if args.scenario_output
            else OUT / "generated_scenarios.csv"
        )
        scenario_csv_path.parent.mkdir(parents=True, exist_ok=True)
        scenario_data = generate_scenarios_from_geometry(
            geom_csv=args.geom,
            n_scenarios=n_scenarios,
            n_modes=args.scenario_modes,
            seed=args.seed,
            Lstrike=args.scenario_lstrike,
            Ldip=args.scenario_ldip,
            Mw_desired=args.scenario_mw,
            alpha=args.scenario_alpha,
            kl_use_hint=args.kl_use,
        )
        scenario_data["df"].to_csv(scenario_csv_path, index=False)
        np.save(OUT / "generated_KL_modes.npy", scenario_data["modes"])
        np.save(OUT / "generated_KL_mean.npy", scenario_data["mean"])
        print(f"Generated {n_scenarios} scenarios -> {scenario_csv_path}")
        if scenario_data["cover_tau"] is not None and args.cover_tau is None:
            args.cover_tau = scenario_data["cover_tau"]
        generated_info = scenario_data.copy()

    # Load scenario coefficients & weights
    if scenario_data is not None:
        df = scenario_data["df"]
        wgts = scenario_data["weights"]
        X = scenario_data["df"].drop(columns=["weight"]).to_numpy(dtype=float)
        N, D = X.shape
    else:
        df = pd.read_csv(args.input)
        if "weight" in df.columns:
            wgts = df["weight"].to_numpy(dtype=float)
            X = df.drop(columns=["weight"]).to_numpy(dtype=float)
        else:
            wgts = np.ones(len(df), dtype=float)
            X = df.to_numpy(dtype=float)
        wgts = wgts / wgts.sum()
        N, D = X.shape

    geom_arr = load_geometry(args.geom)

    if scenario_data is not None:
        modes = scenario_data["modes"]
        mean = scenario_data["mean"]
    else:
        modes = np.load(args.modes)
        mean = np.load(args.mean).ravel()

    Nsub, Nmode_total = modes.shape
    if mean.shape[0] != Nsub:
        raise ValueError("KL_mean length must equal #subfaults in geometry and modes.")

    if args.kl_use > Nmode_total:
        warnings.warn(
            f"Requested kl_use={args.kl_use} exceeds available modes ({Nmode_total}). "
            f"Clamping to {Nmode_total}."
        )
        args.kl_use = Nmode_total

    OKADA_DOMAIN = dict(
        xmin=args.xmin,
        xmax=args.xmax,
        ymin=args.ymin,
        ymax=args.ymax,
        nx=args.nx,
        ny=args.ny,
    )

    # KMeans
    kmeans = KMeans(n_clusters=args.k, random_state=args.seed, n_init="auto")
    kmeans.fit(X, sample_weight=wgts)
    km_centers = kmeans.cluster_centers_
    km_labels = kmeans.predict(X)
    km_cluster_w = np.array([wgts[km_labels == i].sum() for i in range(args.k)])
    km_D = pairwise_dist(X, km_centers)
    km_dmin = km_D.min(axis=1)

    # KMedoids
    if HAVE_SKLEARN_EXTRA:
        kmed = KMedoids(n_clusters=args.k, random_state=args.seed, method="pam")
        kmed.fit(X)
        md_idx = np.array(kmed.medoid_indices_)
        md_labels = kmed.labels_
    else:
        md_idx, md_labels = kmedoids_fallback(X, n_clusters=args.k, seed=args.seed)
    md_medoids = X[md_idx]
    md_cluster_w = np.array([wgts[md_labels == i].sum() for i in range(args.k)])
    md_D = pairwise_dist(X, md_medoids)
    md_dmin = md_D.min(axis=1)

    # Hybrid refine
    max_k = None if args.cover_tau is not None else args.hybrid_max
    hyb_idx, hyb_dmin, hyb_hist = hybrid_refine(
        X,
        md_idx,
        max_k=max_k,
        threshold=args.cover_tau,
    )
    hyb_medoids = X[hyb_idx]
    H_D = pairwise_dist(X, hyb_medoids)
    H_labels = H_D.argmin(axis=1)
    hyb_cluster_w = np.array([wgts[H_labels == i].sum() for i in range(len(hyb_idx))])

    # PCA 2D
    pca = PCA(n_components=2, random_state=args.seed)
    X2 = pca.fit_transform(X)
    km2 = pca.transform(km_centers)
    md2 = pca.transform(md_medoids)
    hy2 = pca.transform(hyb_medoids)

    # --- Figures ---
    plt.figure(figsize=(7, 7))
    plt.scatter(X2[:, 0], X2[:, 1], c="lightgray", s=12, alpha=0.6, label="All scenarios")
    plt.scatter(km2[:, 0], km2[:, 1], c="royalblue", marker="x", s=80, label=f"KMeans ({args.k})")
    plt.scatter(md2[:, 0], md2[:, 1], c="green", marker="o", s=90, edgecolors="red", label=f"KMedoids ({args.k})")
    plt.scatter(hy2[:, 0], hy2[:, 1], c="purple", marker="D", s=90, edgecolors="red", label=f"Hybrid ({len(hyb_idx)})")
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.title("Figure 1. PCA coverage: KMeans vs KMedoids vs Hybrid")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "Figure1_PCA_Coverage.png")

    r = np.sqrt(X2[:, 0] ** 2 + X2[:, 1] ** 2)
    th = np.arctan2(X2[:, 1], X2[:, 0])
    plt.figure(figsize=(7, 7))
    ax = plt.subplot(111, projection="polar")
    ax.scatter(th, r, c="lightgray", s=12, alpha=0.6, label="All scenarios")
    ax.scatter(
        np.arctan2(km2[:, 1], km2[:, 0]),
        np.sqrt(km2[:, 0] ** 2 + km2[:, 1] ** 2),
        c="royalblue",
        marker="x",
        s=80,
        label=f"KMeans ({args.k})",
    )
    ax.scatter(
        np.arctan2(md2[:, 1], md2[:, 0]),
        np.sqrt(md2[:, 0] ** 2 + md2[:, 1] ** 2),
        c="green",
        marker="o",
        s=90,
        label=f"KMedoids ({args.k})",
    )
    ax.scatter(
        np.arctan2(hy2[:, 1], hy2[:, 0]),
        np.sqrt(hy2[:, 0] ** 2 + hy2[:, 1] ** 2),
        c="purple",
        marker="D",
        s=90,
        label=f"Hybrid ({len(hyb_idx)})",
    )
    ax.set_title("Figure 1b. PCA Polar: Angular & radial coverage")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig(FIG / "Figure1b_PCA_Polar.png")

    plt.figure(figsize=(9, 5))
    plt.hist(km_dmin, bins=30, alpha=0.6, label=f"KMeans ({args.k})", color="royalblue")
    plt.hist(md_dmin, bins=30, alpha=0.6, label=f"KMedoids ({args.k})", color="green")
    plt.hist(hyb_dmin, bins=30, alpha=0.6, label=f"Hybrid ({len(hyb_idx)})", color="purple")
    plt.xlabel("Nearest-representative distance")
    plt.ylabel("Count")
    plt.title("Figure 2. Coverage distance distributions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "Figure2_Coverage_Histogram.png")

    if len(hyb_hist) > 1:
        ei = elbow_index(hyb_hist)
        plt.figure(figsize=(8, 5))
        plt.plot(hyb_hist, marker="o", label="Max NN distance")
        if args.cover_tau is not None:
            plt.axhline(args.cover_tau, color="red", ls="--", label=f"Threshold={args.cover_tau}")
        plt.axvline(ei, color="orange", ls="--", label=f"Elbow @ {ei}")
        plt.scatter(ei, hyb_hist[ei], c="orange", s=120)
        plt.xlabel("Refinement step (0=initial medoids)")
        plt.ylabel("Max NN dist")
        plt.title("Figure 3. Elbow curve of hybrid refinement")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIG / "Figure3_Elbow_Curve.png")

    # Energy & amplitude densities
    energy = np.sum(X ** 2, axis=1)
    mean_amp = np.mean(np.abs(X), axis=1)
    grid_e, kde_e = kde_1d(energy)
    grid_a, kde_a = kde_1d(mean_amp)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(grid_e, kde_e, color="royalblue")
    plt.xlabel("||a||^2"); plt.ylabel("PDF")
    plt.title("Figure 8. Energy KDE")
    plt.subplot(1, 2, 2)
    plt.plot(grid_a, kde_a, color="purple")
    plt.xlabel("Mean |a_i|")
    plt.title("Figure 9. Amplitude KDE")
    plt.tight_layout()
    plt.savefig(FIG / "Figure8_9_KDEs.png")

    plt.figure(figsize=(7, 6))
    plt.scatter(mean_amp, energy, c="gray", s=15, alpha=0.6)
    plt.xlabel("Mean |a_i|")
    plt.ylabel("||a||^2")
    plt.title("Figure 10. Energy vs amplitude")
    plt.tight_layout()
    plt.savefig(FIG / "Figure10_Energy_vs_Amplitude.png")

    # --- helper closures for deformation ---
    def build_deformations(indices, label_prefix, figure_prefix):
        if not HAVE_GEOCLAW:
            return pd.DataFrame()
        rows = []
        for i, idx in enumerate(indices):
            a = X[idx]
            slip = build_slip_vector(a, modes, mean, args.kl_use)
            subs = subfaults_from_slip(geom_arr, slip)
            dtopo = compute_okada(subs, OKADA_DOMAIN)
            if dtopo is None:
                continue
            dtopo_path = DTP / f"{label_prefix}_rep_{i:02d}.tt3"
            write_tt3(dtopo, dtopo_path)
            proxy = deformation_proxies(dtopo.dZ)
            proxy["rep_index"] = int(idx)
            proxy["label"] = label_prefix
            rows.append(proxy)
        if not rows:
            return pd.DataFrame()
        df_def = pd.DataFrame(rows)
        return df_def

    df_md_def = build_deformations(md_idx, "KMEDOIDS", "Figure 5")
    df_hy_def = build_deformations(hyb_idx, "HYBRID", "Figure 4")

    if HAVE_KL2D:
        try:
            a_demo = X[hyb_idx[0]] if len(hyb_idx) > 0 else X[0]
            slip_demo = build_slip_vector(a_demo, modes, mean, args.kl_use)
            geom_df = pd.read_csv(args.geom)
            if hasattr(kl2d, "plot_slip_map"):
                kl2d.plot_slip_map(
                    geom_df,
                    slip_demo,
                    str(FIG / "Figure11_Slip_Map_Hybrid_Example.png"),
                )
            if hasattr(kl2d, "plot_energy_kde"):
                kl2d.plot_energy_kde(
                    energy,
                    str(FIG / "Figure12_Energy_KDE_kl2d.png"),
                )
        except Exception as e:
            warnings.warn(f"KL2d_figures hooks failed: {e}")

    pd.DataFrame(km_centers, columns=[f"KL_mode_{i+1}" for i in range(D)]).assign(
        Cluster_Weight=np.round(km_cluster_w, 8)
    ).to_csv(OUT / "reduced_KMeans.csv", index=False)

    pd.DataFrame(md_medoids, columns=[f"KL_mode_{i+1}" for i in range(D)]).assign(
        Cluster_Weight=np.round(md_cluster_w, 8),
        Medoid_Index=md_idx,
    ).to_csv(OUT / "reduced_KMedoids.csv", index=False)

    pd.DataFrame(hyb_medoids, columns=[f"KL_mode_{i+1}" for i in range(D)]).assign(
        Cluster_Weight=np.round(hyb_cluster_w, 8),
        Rep_Index=hyb_idx,
    ).to_csv(OUT / "reduced_Hybrid.csv", index=False)

    if HAVE_GEOCLAW and (len(df_md_def) or len(df_hy_def)):
        plt.figure(figsize=(11, 5))
        if len(df_md_def):
            plt.hist(
                df_md_def["max_uplift"],
                bins=30,
                alpha=0.6,
                label="KMedoids reps",
                color="green",
            )
        if len(df_hy_def):
            plt.hist(
                df_hy_def["max_uplift"],
                bins=30,
                alpha=0.6,
                label="Hybrid reps",
                color="purple",
            )
        plt.xlabel("Max uplift (m)")
        plt.ylabel("Count")
        plt.title("Figure 6. Proxy distribution (max uplift): KMedoids vs Hybrid")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIG / "Figure6_Proxy_Uplift.png")

        plt.figure(figsize=(11, 5))
        if len(df_md_def):
            plt.hist(
                df_md_def["l2"],
                bins=30,
                alpha=0.6,
                label="KMedoids reps",
                color="green",
            )
        if len(df_hy_def):
            plt.hist(
                df_hy_def["l2"],
                bins=30,
                alpha=0.6,
                label="Hybrid reps",
                color="purple",
            )
        plt.xlabel("Deformation L2 norm")
        plt.ylabel("Count")
        plt.title("Figure 7. Proxy distribution (L2): KMedoids vs Hybrid")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIG / "Figure7_Proxy_L2.png")

    with open(OUT / "summary.txt", "w") as f:
        f.write(f"N={N}, D={D}, Nsub={Nsub}, Nmode={Nmode_total}, kl_use={args.kl_use}\n")
        f.write(f"KMeans K={args.k}, KMedoids K={args.k}, Hybrid size={len(hyb_idx)}\n")
        f.write("Coverage (mean/min/max dmin):\n")
        f.write(f"  KMeans  : {km_dmin.mean():.3f} / {km_dmin.min():.3f} / {km_dmin.max():.3f}\n")
        f.write(f"  KMedoids: {md_dmin.mean():.3f} / {md_dmin.min():.3f} / {md_dmin.max():.3f}\n")
        f.write(f"  Hybrid  : {hyb_dmin.mean():.3f} / {hyb_dmin.min():.3f} / {hyb_dmin.max():.3f}\n")
        if generated_info is not None:
            f.write("\nScenario generation metadata:\n")
            f.write(
                f"  Count={len(generated_info['df'])}, modes_used={generated_info['df'].shape[1]-1}, "
                f"alpha={generated_info['alpha']}, Mw={generated_info['Mw']}\n"
            )
            f.write(
                f"  Lstrike={generated_info['Lstrike']}, Ldip={generated_info['Ldip']}, "
                f"mean_slip={generated_info['mean_slip']:.3f} m\n"
            )
            if generated_info["cover_tau"] is not None:
                f.write(f"  cover_tau_auto={generated_info['cover_tau']:.4f}\n")

    print("Done.")
    print(f"Outputs  -> {OUT}")
    print(f"Figures  -> {FIG}")
    print(f"dtopo    -> {DTP} (.tt3 files, if GeoClaw available)")


if __name__ == "__main__":
    main()
