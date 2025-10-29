"""
PTHA Scenario Reduction — Physics-Wired (CSZ)
---------------------------------------------
- Reads CSZ subfault geometry and KL basis to build physically consistent slip realizations
- Runs KMeans, KMedoids (sklearn-extra), and Hybrid refinement
- Produces Q1 figures (PCA, polar, coverage, elbow, KDEs, energy-probability)
- Generates GeoClaw Okada .tt3 files for representatives (Hybrid + K-Medoids)
- Ready to plug into GeoClaw fgmax later

Inputs (default names; override via CLI):
  CSZe01.csv       : scenarios x KL coefficients (optional 'weight' column)
  CSZ_geometry.csv : subfault geometry (lon,lat,depth,length,width,strike,dip,rake)
  KL_modes.npy     : (Nsubfault, Nmode)  matrix Φ of KL spatial modes
  KL_mean.npy      : (Nsubfault,)        mean slip \bar{s}

Usage examples:
  python PTHA_CSZ_Physics_Wired.py --input CSZe01.csv --geom CSZ_geometry.csv \
      --modes KL_modes.npy --mean KL_mean.npy --k 20 --hybrid_max 20 --kl_use 10

  python PTHA_CSZ_Physics_Wired.py --input CSZe01.csv --geom CSZ_geometry.csv \
      --modes KL_modes.npy --mean KL_mean.npy --k 20 --cover_tau 5.0 --kl_use 12

Notes:
- If KL2d_figures.py is present, the script attempts to import its plotting helpers; otherwise it uses built-in KDE plots.
- Requires: numpy, pandas, matplotlib, scikit-learn, scikit-learn-extra, (optional) clawpack.geoclaw
"""

import os, sys, math, argparse, warnings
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
    warnings.warn("scikit-learn-extra not found. Using a small fallback KMedoids (unweighted).")

# Optional GeoClaw
try:
    from clawpack.geoclaw import dtopotools
    HAVE_GEOCLAW = True
except Exception:
    HAVE_GEOCLAW = False
    warnings.warn("GeoClaw not found. Deformation & .tt3 export will be skipped.")

# Optional KL2d_figures helpers
HAVE_KL2D = False
try:
    import KL2d_figures as kl2d
    HAVE_KL2D = True
except Exception:
    HAVE_KL2D = False

mpl.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
    "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "font.family": "serif",
    "mathtext.fontset": "dejavuserif", "axes.grid": True, "grid.linestyle": ":", "grid.alpha": 0.4,
})

# ----------------- helpers -----------------
def pairwise_dist(X, Y):
    X2 = np.sum(X**2, axis=1, keepdims=True)
    Y2 = np.sum(Y**2, axis=1, keepdims=True).T
    return np.sqrt(np.maximum(X2 + Y2 - 2 * X @ Y.T, 0.0))

def elbow_index(y):
    x = np.arange(len(y))
    x0, y0 = x[0], y[0]; x1, y1 = x[-1], y[-1]
    denom = math.hypot(x1-x0, y1-y0)
    if denom == 0: return 0
    d = np.abs((y1-y0)*x - (x1-x0)*y + x1*y0 - y1*x0) / denom
    return int(np.argmax(d))

def kmedoids_fallback(X, n_clusters, max_iter=100, seed=42):
    rng = np.random.default_rng(seed); N = X.shape[0]
    centers = [rng.integers(N)]
    dmin = pairwise_dist(X, X[centers]).min(axis=1)
    for _ in range(1, n_clusters):
        prob = dmin / (dmin.sum() + 1e-12)
        centers.append(rng.choice(N, p=prob))
        dmin = np.minimum(dmin, pairwise_dist(X, X[centers[-1:]]).ravel())
    centers = np.array(centers, dtype=int)
    for _ in range(max_iter):
        D = pairwise_dist(X, X[centers]); labels = D.argmin(axis=1); changed = False
        for j in range(n_clusters):
            idx = np.where(labels == j)[0]
            if idx.size == 0: continue
            subD = pairwise_dist(X[idx], X[idx]); costs = subD.sum(axis=1)
            best = idx[np.argmin(costs)]
            if best != centers[j]: centers[j] = best; changed = True
        if not changed: break
    D = pairwise_dist(X, X[centers]); labels = D.argmin(axis=1)
    return centers, labels

def hybrid_refine(X, initial_indices, max_k=None, threshold=None):
    S = list(initial_indices)
    D = pairwise_dist(X, X[S]); dmin = D.min(axis=1); history = [dmin.max()]
    while True:
        if threshold is not None and dmin.max() <= threshold: break
        if max_k is not None and len(S) >= max_k: break
        i = int(np.argmax(dmin)); S.append(i)
        dmin = np.minimum(dmin, pairwise_dist(X, X[[i]]).ravel()); history.append(dmin.max())
    return np.array(S), dmin, history

# KDE (pure NumPy)
def silverman_bandwidth(x):
    x = np.asarray(x).ravel(); n = len(x)
    std = np.std(x, ddof=1) if n > 1 else 1.0
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    sigma = min(std, iqr/1.349) if iqr > 0 else std
    return 1.06 * sigma * (n ** (-1/5)) if n > 1 else 1.0

def kde_1d(x, grid=None, bandwidth=None):
    x = np.asarray(x).ravel()
    if grid is None:
        xmin, xmax = np.min(x), np.max(x); pad = 0.1 * (xmax - xmin + 1e-12)
        grid = np.linspace(xmin - pad, xmax + pad, 200)
    if bandwidth is None:
        bandwidth = silverman_bandwidth(x)
    diffs = (grid[None, :] - x[:, None]) / bandwidth
    K = np.exp(-0.5 * diffs**2) / (np.sqrt(2*np.pi) * bandwidth)
    return grid, K.mean(axis=0)

# ----------------- physics wiring -----------------
def load_geometry(geom_csv):
    g = pd.read_csv(geom_csv)
    required = ["lon","lat","depth","length","width","strike","dip","rake"]
    missing = [c for c in required if c not in g.columns]
    if missing:
        raise ValueError(f"Geometry CSV missing columns: {missing}")
    return g[required].to_numpy(dtype=float)  # (Nsub, 8)

def build_slip_vector(a, modes, mean, kl_use):
    """slip = mean + modes[:,:kl_use] @ a[:kl_use]"""
    Φ = modes[:, :kl_use] if kl_use is not None else modes
    ak = a[:Φ.shape[1]]
    slip = mean + Φ @ ak
    slip = np.maximum(slip, 0.0)  # non-negative slip (optional; remove if not desired)
    return slip  # (Nsub,)

def subfaults_from_slip(geom_arr, slip):
    """Map (Nsub,8) geometry and slip (Nsub,) to list of dtopotools.SubFault"""
    if not HAVE_GEOCLAW: return None
    subs = []
    for (lon,lat,depth,length,width,strike,dip,rake), s in zip(geom_arr, slip):
        sf = dtopotools.SubFault()
        sf.longitude = float(lon); sf.latitude  = float(lat)
        sf.depth     = float(depth)
        sf.length    = float(length); sf.width   = float(width)
        sf.strike    = float(strike); sf.dip     = float(dip); sf.rake = float(rake)
        sf.slip      = float(s)
        subs.append(sf)
    return subs

def compute_okada(subfaults, domain):
    if (not HAVE_GEOCLAW) or (subfaults is None): return None
    sfs = dtopotools.SubFaults(); [sfs.append(s) for s in subfaults]
    fault = dtopotools.Fault(); fault.subfaults = sfs
    x = np.linspace(domain['xmin'], domain['xmax'], domain['nx'])
    y = np.linspace(domain['ymin'], domain['ymax'], domain['ny'])
    return fault.create_dtopography(x=x, y=y, times=[0.0])

def deformation_proxies(dZ, thresh=0.01):
    eta = dZ[0] if dZ.ndim == 3 else dZ
    mx = float(np.nanmax(eta)); mn = float(np.nanmin(eta))
    l2 = float(np.sqrt(np.nanmean(eta**2))); l1 = float(np.nanmean(np.abs(eta)))
    area = float(np.mean(np.abs(eta) > thresh))
    return dict(max_uplift=mx, max_subsidence=mn, l2=l2, l1=l1, area_frac=area)

def write_tt3(dtopo, out_path):
    if dtopo is None: return False
    dtopo.write(str(out_path), dtopo_type=3); return True

# ----------------- main -----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default="CSZe01.csv")
    ap.add_argument("--geom", type=str, default="CSZ_geometry.csv")
    ap.add_argument("--modes", type=str, default="KL_modes.npy")
    ap.add_argument("--mean", type=str, default="KL_mean.npy")
    ap.add_argument("--kl_use", type=int, default=10, help="Number of KL modes to use from the basis")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--hybrid_max", type=int, default=20)
    ap.add_argument("--cover_tau", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="outputs")
    ap.add_argument("--xmin", type=float, default=-2e5); ap.add_argument("--xmax", type=float, default=2e5)
    ap.add_argument("--ymin", type=float, default=-2e5); ap.add_argument("--ymax", type=float, default=2e5)
    ap.add_argument("--nx", type=int, default=201); ap.add_argument("--ny", type=int, default=201)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    OUT = Path(args.outdir); FIG = OUT/"figures"; DTP = OUT/"dtopo"
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True); DTP.mkdir(parents=True, exist_ok=True)

    # Load inputs
    df = pd.read_csv(args.input)
    if "weight" in df.columns:
        wgts = df["weight"].to_numpy(dtype=float); X = df.drop(columns=["weight"]).to_numpy(dtype=float)
    else:
        wgts = np.ones(len(df), dtype=float); X = df.to_numpy(dtype=float)
    wgts = wgts / wgts.sum(); N, D = X.shape

    geom_arr = load_geometry(args.geom)         # (Nsub, 8)
    modes = np.load(args.modes)                 # (Nsub, Nmode)
    mean  = np.load(args.mean).ravel()          # (Nsub,)
    Nsub, Nmode = modes.shape
    if mean.shape[0] != Nsub: raise ValueError("KL_mean length must equal #subfaults in geometry and modes.")

    OKADA_DOMAIN = dict(xmin=args.xmin, xmax=args.xmax, ymin=args.ymin, ymax=args.ymax, nx=args.nx, ny=args.ny)

    # KMeans
    kmeans = KMeans(n_clusters=args.k, random_state=args.seed, n_init="auto")
    kmeans.fit(X, sample_weight=wgts)
    km_centers = kmeans.cluster_centers_; km_labels = kmeans.predict(X)
    km_cluster_w = np.array([wgts[km_labels==i].sum() for i in range(args.k)])
    km_D = pairwise_dist(X, km_centers); km_dmin = km_D.min(axis=1)

    # KMedoids
    if HAVE_SKLEARN_EXTRA:
        kmed = KMedoids(n_clusters=args.k, random_state=args.seed, method="pam"); kmed.fit(X)
        md_idx = np.array(kmed.medoid_indices_); md_labels = kmed.labels_
    else:
        md_idx, md_labels = kmedoids_fallback(X, n_clusters=args.k, seed=args.seed)
    md_medoids = X[md_idx]; md_cluster_w = np.array([wgts[md_labels==i].sum() for i in range(args.k)])
    md_D = pairwise_dist(X, md_medoids); md_dmin = md_D.min(axis=1)

    # Hybrid refine
    max_k = None if args.cover_tau is not None else args.hybrid_max
    hyb_idx, hyb_dmin, hyb_hist = hybrid_refine(X, md_idx, max_k=max_k, threshold=args.cover_tau)
    hyb_medoids = X[hyb_idx]; H_D = pairwise_dist(X, hyb_medoids); H_labels = H_D.argmin(axis=1)
    hyb_cluster_w = np.array([wgts[H_labels==i].sum() for i in range(len(hyb_idx))])

    # PCA 2D
    pca = PCA(n_components=2, random_state=args.seed)
    X2 = pca.fit_transform(X); km2 = pca.transform(km_centers); md2 = pca.transform(md_medoids); hy2 = pca.transform(hyb_medoids)

    # --- Figures 1,1b,2,3 ---
    plt.figure(figsize=(7,7))
    plt.scatter(X2[:,0], X2[:,1], c="lightgray", s=12, alpha=0.6, label="All scenarios")
    plt.scatter(km2[:,0], km2[:,1], c="royalblue", marker="x", s=80, label=f"KMeans ({args.k})")
    plt.scatter(md2[:,0], md2[:,1], c="green", marker="o", s=90, edgecolors="red", label=f"KMedoids ({args.k})")
    plt.scatter(hy2[:,0], hy2[:,1], c="purple", marker="D", s=90, edgecolors="red", label=f"Hybrid ({len(hyb_idx)})")
    plt.xlabel("PCA-1"); plt.ylabel("PCA-2"); plt.title("Figure 1. PCA coverage: KMeans vs KMedoids vs Hybrid")
    plt.legend(); plt.tight_layout(); plt.savefig(FIG/"Figure1_PCA_Coverage.png")

    r = np.sqrt(X2[:,0]**2 + X2[:,1]**2); th = np.arctan2(X2[:,1], X2[:,0])
    plt.figure(figsize=(7,7)); ax = plt.subplot(111, projection='polar')
    ax.scatter(th, r, c="lightgray", s=12, alpha=0.6, label="All scenarios")
    ax.scatter(np.arctan2(km2[:,1],km2[:,0]), np.sqrt(km2[:,0]**2+km2[:,1]**2), c="royalblue", marker="x", s=80, label=f"KMeans ({args.k})")
    ax.scatter(np.arctan2(md2[:,1],md2[:,0]), np.sqrt(md2[:,0]**2+md2[:,1]**2), c="green", marker="o", s=90, label=f"KMedoids ({args.k})")
    ax.scatter(np.arctan2(hy2[:,1],hy2[:,0]), np.sqrt(hy2[:,0]**2+hy2[:,1]**2), c="purple", marker="D", s=90, label=f"Hybrid ({len(hyb_idx)})")
    ax.set_title("Figure 1b. PCA Polar: Angular & radial coverage")
    ax.legend(loc='upper right', bbox_to_anchor=(1.3,1.1)); plt.tight_layout(); plt.savefig(FIG/"Figure1b_PCA_Polar.png")

    plt.figure(figsize=(9,5))
    plt.hist(km_dmin, bins=30, alpha=0.6, label=f"KMeans ({args.k})", color="royalblue")
    plt.hist(md_dmin, bins=30, alpha=0.6, label=f"KMedoids ({args.k})", color="green")
    plt.hist(hyb_dmin, bins=30, alpha=0.6, label=f"Hybrid ({len(hyb_idx)})", color="purple")
    plt.xlabel("Nearest-representative distance"); plt.ylabel("Count")
    plt.title("Figure 2. Coverage distance distributions")
    plt.legend(); plt.tight_layout(); plt.savefig(FIG/"Figure2_Coverage_Histogram.png")

    if len(hyb_hist)>1:
        ei = elbow_index(hyb_hist)
        plt.figure(figsize=(8,5))
        plt.plot(hyb_hist, marker="o", label="Max NN distance")
        if args.cover_tau is not None: plt.axhline(args.cover_tau, color="red", ls="--", label=f"Threshold={args.cover_tau}")
        plt.axvline(ei, color="orange", ls="--", label=f"Elbow @ {ei}")
        plt.scatter(ei, hyb_hist[ei], c="orange", s=120)
        plt.xlabel("Refinement step (0=initial medoids)"); plt.ylabel("Max NN dist")
        plt.title("Figure 3. Elbow curve of hybrid refinement"); plt.legend(); plt.tight_layout()
        plt.savefig(FIG/"Figure3_Elbow_Curve.png")

    # --- Figures 8-10: KDE energy & amps; energy-probability ---
    energy = np.sum(X[:,:args.kl_use]**2, axis=1) if args.kl_use>0 else np.sum(X**2, axis=1)
    gE, dE = kde_1d(energy)
    plt.figure(figsize=(8,5)); plt.plot(gE, dE, 'k-', lw=2); plt.fill_between(gE, 0, dE, color='lightblue', alpha=0.5)
    plt.title("Figure 8. KDE of total slip energy (Σ KL²)"); plt.xlabel("Slip energy proxy"); plt.ylabel("Density")
    plt.tight_layout(); plt.savefig(FIG/"Figure8_KDE_Energy.png")

    if D>=2:
        g1,d1 = kde_1d(X[:,0]); g2,d2 = kde_1d(X[:,1])
        plt.figure(figsize=(10,4))
        plt.subplot(1,2,1); plt.plot(g1,d1,'k-'); plt.fill_between(g1,0,d1,color='navajowhite',alpha=0.6)
        plt.title("Figure 9a. KDE of KL mode 1"); plt.xlabel("KL1"); plt.ylabel("Density")
        plt.subplot(1,2,2); plt.plot(g2,d2,'k-'); plt.fill_between(g2,0,d2,color='palegreen',alpha=0.6)
        plt.title("Figure 9b. KDE of KL mode 2"); plt.xlabel("KL2")
        plt.tight_layout(); plt.savefig(FIG/"Figure9_KDE_Amplitudes.png")

    plt.figure(figsize=(8,5))
    plt.scatter(energy, wgts, c="lightgray", s=14, alpha=0.6, label="All scenarios")
    plt.scatter(energy[hyb_idx], wgts[hyb_idx], c="purple", edgecolors="red", s=60, label="Hybrid reps")
    plt.xlabel("Slip energy proxy (Σ KL²)"); plt.ylabel("Scenario probability weight")
    plt.title("Figure 10. Energy–probability space with Hybrid representatives")
    plt.legend(); plt.tight_layout(); plt.savefig(FIG/"Figure10_Energy_Probability.png")

    # --- Source deformation & .tt3 for representatives (physics-wired) ---
    def build_deformations(indices, tag, fig_prefix):
        records = []
        if not HAVE_GEOCLAW: return pd.DataFrame(columns=["Scenario_Index","Set","max_uplift","max_subsidence","l2","l1","area_frac"])
        for r, idx in enumerate(indices):
            a = X[idx]                 # KL coeffs for scenario
            slip = build_slip_vector(a, modes, mean, args.kl_use)  # (Nsub,)
            subs = subfaults_from_slip(geom_arr, slip)
            dtopo = compute_okada(subs, OKADA_DOMAIN)
            if dtopo is None: continue
            prx = deformation_proxies(dtopo.dZ); records.append(dict(Scenario_Index=int(idx), Set=tag, **prx))
            write_tt3(dtopo, (DTP / f"{tag}_scenario_{idx}.tt3"))
            if r < 6:
                eta = dtopo.dZ[0]
                extent = (OKADA_DOMAIN['xmin'], OKADA_DOMAIN['xmax'], OKADA_DOMAIN['ymin'], OKADA_DOMAIN['ymax'])
                plt.figure(figsize=(5.6,4.5))
                im = plt.imshow(eta, origin="lower", extent=extent, cmap="coolwarm")
                plt.colorbar(im, label="Δseafloor (m)")
                plt.title(f"{fig_prefix}: Okada deformation (idx={idx})")
                plt.xlabel("x (m)"); plt.ylabel("y (m)")
                plt.tight_layout(); plt.savefig(FIG/f"{fig_prefix.replace(' ','')}_idx{idx}.png"); plt.close()
        return pd.DataFrame.from_records(records)

    df_md_def = build_deformations(md_idx, "KMEDOIDS", "Figure 5")
    df_hy_def = build_deformations(hyb_idx, "HYBRID",   "Figure 4")

    # Figures 11–12: slip maps (optional, if KL2d_figures available)
    if HAVE_KL2D:
        try:
            # Example hooks; you may adapt to your kl2d API
            #  - plot_slip_map expects (geometry, slip) and saves a figure
            a_demo = X[hyb_idx[0]] if len(hyb_idx)>0 else X[0]
            slip_demo = build_slip_vector(a_demo, modes, mean, args.kl_use)
            # Suppose kl2d has a function like plot_slip_map(geom_df, slip, outpath)
            geom_df = pd.read_csv(args.geom)
            if hasattr(kl2d, "plot_slip_map"):
                kl2d.plot_slip_map(geom_df, slip_demo, str(FIG/"Figure11_Slip_Map_Hybrid_Example.png"))
            if hasattr(kl2d, "plot_energy_kde"):
                kl2d.plot_energy_kde(energy, str(FIG/"Figure12_Energy_KDE_kl2d.png"))
        except Exception as e:
            warnings.warn(f"KL2d_figures hooks failed: {e}")

    # Save reduced tables
    pd.DataFrame(km_centers, columns=[f"KL_mode_{i+1}" for i in range(D)]).assign(Cluster_Weight=np.round(km_cluster_w,8))\
      .to_csv(OUT/"reduced_KMeans.csv", index=False)
    pd.DataFrame(md_medoids, columns=[f"KL_mode_{i+1}" for i in range(D)]).assign(Cluster_Weight=np.round(md_cluster_w,8), Medoid_Index=md_idx)\
      .to_csv(OUT/"reduced_KMedoids.csv", index=False)
    pd.DataFrame(hyb_medoids, columns=[f"KL_mode_{i+1}" for i in range(D)]).assign(Cluster_Weight=np.round(hyb_cluster_w,8), Rep_Index=hyb_idx)\
      .to_csv(OUT/"reduced_Hybrid.csv", index=False)

    # Proxy distributions (if any)
    if HAVE_GEOCLAW and (len(df_md_def) or len(df_hy_def)):
        plt.figure(figsize=(11,5))
        if len(df_md_def): plt.hist(df_md_def["max_uplift"], bins=30, alpha=0.6, label="KMedoids reps", color="green")
        if len(df_hy_def): plt.hist(df_hy_def["max_uplift"], bins=30, alpha=0.6, label="Hybrid reps", color="purple")
        plt.xlabel("Max uplift (m)"); plt.ylabel("Count")
        plt.title("Figure 6. Proxy distribution (max uplift): KMedoids vs Hybrid")
        plt.legend(); plt.tight_layout(); plt.savefig(FIG/"Figure6_Proxy_Uplift.png")

        plt.figure(figsize=(11,5))
        if len(df_md_def): plt.hist(df_md_def["l2"], bins=30, alpha=0.6, label="KMedoids reps", color="green")
        if len(df_hy_def): plt.hist(df_hy_def["l2"], bins=30, alpha=0.6, label="Hybrid reps", color="purple")
        plt.xlabel("Deformation L2 norm"); plt.ylabel("Count")
        plt.title("Figure 7. Proxy distribution (L2): KMedoids vs Hybrid")
        plt.legend(); plt.tight_layout(); plt.savefig(FIG/"Figure7_Proxy_L2.png")

    with open(OUT/"summary.txt", "w") as f:
        f.write(f"N={N}, D={D}, Nsub={Nsub}, Nmode={Nmode}, kl_use={args.kl_use}\n")
        f.write(f"KMeans K={args.k}, KMedoids K={args.k}, Hybrid size={len(hyb_idx)}\n")
        f.write("Coverage (mean/min/max dmin):\n")
        f.write(f"  KMeans  : {km_dmin.mean():.3f} / {km_dmin.min():.3f} / {km_dmin.max():.3f}\n")
        f.write(f"  KMedoids: {md_dmin.mean():.3f} / {md_dmin.min():.3f} / {md_dmin.max():.3f}\n")
        f.write(f"  Hybrid  : {hyb_dmin.mean():.3f} / {hyb_dmin.min():.3f} / {hyb_dmin.max():.3f}\n")

    print("Done.")
    print(f"Outputs  -> {OUT}"); print(f"Figures  -> {FIG}"); print(f"dtopo    -> {DTP} (.tt3 files, if GeoClaw available)")

if __name__ == "__main__":
    main()
