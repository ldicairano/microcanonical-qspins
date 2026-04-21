"""
Model in "Ensemble Inequivalence in Long-Range Quantum Systems" Phys. Rev. Lett. 133, 050403
https://doi.org/10.1103/PhysRevLett.133.050403
 via COAREA with PARAMETRIC BRANCH integration.

Model:
    H_N/N  ->  e(s, m_z) = -J s^2 m_z^2 - h s sqrt(1 - m_z^2) - K s^4 m_z^4

Strategy:
  Instead of using marching squares on a 2D grid (which mishandles the
  singularity at Lifshitz transitions of the iso-energy curve), we
  parametrize the iso-energy curve {e(s, m_z) = eps} by m_z, and for
  each m_z solve the QUARTIC equation
      K m_z^4 s^4 + J m_z^2 s^2 + h sqrt(1-m_z^2) s + eps = 0
  in closed form (or via np.roots). This yields up to 4 real branches
  s_j(m_z; eps) for s in (0, 1].

  Along each branch, the coarea integrand is:
      ρ_N(s_j) * sqrt(1 + (ds_j/dm_z)^2) / |∇e|
  where ds_j/dm_z comes from implicit differentiation:
      ds_j/dm_z = - (∂e/∂m_z) / (∂e/∂s)     evaluated on the branch.

  Using sqrt(1 + (ds/dm_z)^2) = |∇e| / |∂e/∂s| simplifies things:
      integrand = ρ_N(s_j) / |∂e/∂s|
  integrated over m_z ∈ [-1, 1] along each branch.

  We use scipy.integrate.quad (adaptive Gauss-Kronrod) to get accurate
  results even near Lifshitz points where branches merge.

Usage:
    python DoS_coarea_parametric.py --K 0.05
    python DoS_coarea_parametric.py --K 0.3 --n_eps 300
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from scipy.interpolate import UnivariateSpline
from scipy.integrate import quad
import argparse
import time
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

# =========================================================
#  ARGUMENTS
# =========================================================
parser = argparse.ArgumentParser(description="Coarea on quartic spin model (parametric)")
parser.add_argument('--K', type=float, required=True, help='quartic coupling')
parser.add_argument('--J', type=float, default=1.0)
parser.add_argument('--h', type=float, default=0.8)
parser.add_argument('--Nlist', type=float, nargs='+',
                    default=[ 800, 3200, 12800, 50000,100000,200000,500000,1000000],
                    help='list of N values')
parser.add_argument('--n_eps', type=int, default=200)
parser.add_argument('--eps_min', type=float, default=None)
parser.add_argument('--eps_max', type=float, default=None)
parser.add_argument('--eps_halfwidth', type=float, default=0.15,
                    help='half-width of eps range around critical energy')
parser.add_argument('--quad_eps', type=float, default=1e-8,
                    help='relative tolerance for quad integration')
args = parser.parse_args()

J = args.J
h = args.h
K = args.K
N_values = [int(n) for n in args.Nlist]
n_eps = args.n_eps

# Critical energy (reference) — LMG-pure result, good for K small
eps_c = -h**2 / (2 * J)

# Auto-range around eps_c
if args.eps_min is None:
    eps_min = eps_c - args.eps_halfwidth
else:
    eps_min = args.eps_min
if args.eps_max is None:
    eps_max = eps_c + args.eps_halfwidth
else:
    eps_max = args.eps_max

print(f"quartic spin model: J={J}, h={h}, K={K}")
print(f"eps_c (LMG critical) = {eps_c:.4f}")
print(f"eps range: [{eps_min:.4f}, {eps_max:.4f}], {n_eps} points")
print(f"N values: {N_values}")


# =========================================================
#  CORE FUNCTIONS
# =========================================================

def Stir(s):
    """Binomial entropy per spin."""
    s = np.clip(s, 1e-14, 1 - 1e-14)
    return -0.5*(1+s)*np.log((1+s)/2) - 0.5*(1-s)*np.log((1-s)/2)


def energy(s, m_z):
    return -J*s*s*m_z*m_z - h*s*np.sqrt(max(1-m_z*m_z, 0)) - K*s**4*m_z**4


def de_ds(s, m_z):
    c = np.sqrt(max(1-m_z*m_z, 1e-16))
    return -2*J*s*m_z**2 - h*c - 4*K*s**3*m_z**4


def s_branches(m_z, eps):
    """Solve e(s, m_z) = eps for s in (0, 1].
    Returns a list of real roots, sorted.
    The equation is:
        K m_z^4 s^4 + J m_z^2 s^2 + h sqrt(1-m_z^2) s + eps = 0
    """
    c = np.sqrt(max(1 - m_z*m_z, 0))
    if abs(m_z) < 1e-12:
        # degenerate: e(s, 0) = -h s, so s = -eps/h
        s_val = -eps/h
        return [s_val] if 1e-8 < s_val < 1 - 1e-8 else []
    
    coeffs = [K*m_z**4, 0.0, J*m_z**2, h*c, eps]
    # Remove leading zeros (if K=0 for instance)
    while len(coeffs) > 1 and abs(coeffs[0]) < 1e-15:
        coeffs = coeffs[1:]
    if len(coeffs) <= 1:
        return []
    
    roots = np.roots(coeffs)
    real_roots = []
    for r in roots:
        if abs(r.imag) < 1e-8:
            s = r.real
            if 1e-8 < s < 1 - 1e-8:
                real_roots.append(s)
    return sorted(real_roots)


def integrand_logspace(m_z, eps, N):
    """
    For a given (m_z, eps), sum over all branches s_j:
      contribution = ρ_N(s_j) / |de/ds(s_j, m_z)|
    Return log-space for stability: log(sum_j contribution_j).
    
    Returns -np.inf if no valid branch.
    """
    roots = s_branches(m_z, eps)
    if not roots:
        return -np.inf
    
    log_terms = []
    for s in roots:
        dds = de_ds(s, m_z)
        if abs(dds) < 1e-14:
            # Singular — this is where branches merge (Lifshitz).
            # Skip; the integral handles it via adaptive quadrature elsewhere.
            continue
        # log ρ_N(s) = 2 log N + log s - log 4 + N Stir(s)
        log_rho = 2*np.log(N) + np.log(s) - np.log(4) + N*Stir(s)
        log_val = log_rho - np.log(abs(dds))
        log_terms.append(log_val)
    
    if not log_terms:
        return -np.inf
    log_terms = np.array(log_terms)
    M = log_terms.max()
    return float(np.log(np.sum(np.exp(log_terms - M))) + M)


def log_Omega_parametric(eps, N, log_offset=None, epsabs=1e-12, epsrel=1e-8):
    """
    Compute log Omega_N(eps) via parametric integration over m_z ∈ [-1, 1].
    Uses adaptive peak localization for large N.
    """
    # Step 1: coarse scan with resolution scaling with N
    # Peak width ~ 1/sqrt(N), so we need at least ~10 points per peak
    n_scan = max(1000, int(30 * np.sqrt(N / 100)))  # adaptive
    n_scan = min(n_scan, 10000)  # cap for speed
    m_scan = np.linspace(-0.999, 0.999, n_scan)
    vals = np.array([integrand_logspace(m, eps, N) for m in m_scan])
    finite_mask = np.isfinite(vals)
    if not finite_mask.any():
        return -np.inf
    
    # Locate maxima — can be multiple (ordered and disordered branches)
    finite_vals = vals.copy()
    finite_vals[~finite_mask] = -np.inf
    M = finite_vals.max()
    
    # Find local maxima for breakpoints to pass to quad
    peak_indices = []
    for i in range(1, len(vals) - 1):
        if finite_mask[i] and finite_mask[i-1] and finite_mask[i+1]:
            if vals[i] > vals[i-1] and vals[i] >= vals[i+1] and vals[i] > M - 10:
                peak_indices.append(i)
    peak_points = [m_scan[i] for i in peak_indices]
    # also include 0 (symmetry point / degenerate quartic)
    if 0.0 not in peak_points:
        peak_points.append(0.0)
    peak_points = sorted(set([round(p, 6) for p in peak_points]))
    # restrict to interior
    peak_points = [p for p in peak_points if -0.999 < p < 0.999]
    
    def shifted_integrand(m_z):
        v = integrand_logspace(m_z, eps, N)
        if not np.isfinite(v):
            return 0.0
        return np.exp(v - M)
    
    try:
        integral, err = quad(shifted_integrand, -1+1e-7, 1-1e-7,
                             limit=1000, epsabs=epsabs, epsrel=epsrel,
                             points=peak_points if peak_points else None)
    except Exception:
        return -np.inf
    
    if integral <= 0 or not np.isfinite(integral):
        return -np.inf
    
    return M + np.log(integral)


def s_inf(eps, n_mz=5000):
    """Thermodynamic limit: sup of Stir(s) on iso-energy curve."""
    best = -np.inf
    mzs = np.linspace(-0.9999, 0.9999, n_mz)
    for mz in mzs:
        roots = s_branches(mz, eps)
        for s in roots:
            v = Stir(s)
            if v > best:
                best = v
    # Also m_z = 0 branch (disordered)
    s_d = -eps/h
    if 1e-9 < s_d < 1 - 1e-9:
        v = Stir(s_d)
        if v > best:
            best = v
    return best


# =========================================================
#  MAIN
# =========================================================
if __name__ == "__main__":
    eps_grid = np.linspace(eps_min, eps_max, n_eps)
    deps = eps_grid[1] - eps_grid[0]
    
    curves = {}
    for N in N_values:
        print(f"\nN = {N}")
        t0 = time.time()
        log_om = np.zeros_like(eps_grid)
        for i, e in enumerate(eps_grid):
            log_om[i] = log_Omega_parametric(e, N)
            if i % 50 == 0 and i > 0:
                print(f"  ...{i}/{len(eps_grid)} in {time.time()-t0:.1f}s")
        curves[N] = log_om / N
        print(f"  done in {time.time()-t0:.1f}s")
    
    print("\nThermodynamic limit (sup of Stir)...")
    t0 = time.time()
    s_inf_vals = np.array([s_inf(e) for e in eps_grid])
    print(f"  done in {time.time()-t0:.1f}s")
    
    # Derivatives via spline
    def deriv_spline(eps, vals, k=4):
        valid = np.isfinite(vals)
        if valid.sum() < 10:
            beta = np.gradient(vals, eps[1]-eps[0])
            spp = np.gradient(beta, eps[1]-eps[0])
            return beta, spp
        try:
            sp = UnivariateSpline(eps[valid], vals[valid], k=k, s=0)
            return sp.derivative(1)(eps), sp.derivative(2)(eps)
        except Exception:
            beta = np.gradient(vals, eps[1]-eps[0])
            spp = np.gradient(beta, eps[1]-eps[0])
            return beta, spp
    
    beta_inf_vals, spp_inf_vals = deriv_spline(eps_grid, s_inf_vals)
    finite_beta = {}
    finite_spp = {}
    for N in N_values:
        finite_beta[N], finite_spp[N] = deriv_spline(eps_grid, curves[N])
    
    # =========================================================
    #  SAVE DATA
    # =========================================================
    header_parts = ["eps", "s_inf", "beta_inf"]
    for N in N_values:
        header_parts.append(f"s_N{N}")
        header_parts.append(f"beta_N{N}")
    header = "  ".join(header_parts)
    
    data_cols = [eps_grid, s_inf_vals, beta_inf_vals]
    for N in N_values:
        data_cols.append(curves[N])
        data_cols.append(finite_beta[N])
    data = np.column_stack(data_cols)
    
    outfile = f'quartic_K{K}_param_data.txt'
    np.savetxt(outfile, data, header=header, fmt='%.8e')
    print(f"\nSaved data: {outfile}")
    
    # =========================================================
    #  PLOT
    # =========================================================
    fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)
    colors = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5'][:len(N_values)]
    
    axes[0].plot(eps_grid, s_inf_vals, 'k--', lw=2.2, label=r'$N\to\infty$', alpha=0.9)
    axes[1].plot(eps_grid, beta_inf_vals, 'k--', lw=2.2, alpha=0.9)
    axes[2].plot(eps_grid, spp_inf_vals, 'k--', lw=2.2, alpha=0.9)
    
    for N, c in zip(N_values, colors):
        axes[0].plot(eps_grid, curves[N], color=c, lw=1.7, label=f'N = {N}')
        axes[1].plot(eps_grid, finite_beta[N], color=c, lw=1.7)
        axes[2].plot(eps_grid, finite_spp[N], color=c, lw=1.7)
    
    axes[0].set_ylabel(r'$s_N(\varepsilon)$', fontsize=13)
    axes[1].set_ylabel(r"$\beta_N(\varepsilon)$", fontsize=13)
    axes[2].set_ylabel(r"$s_N''(\varepsilon)$", fontsize=13)
    axes[2].set_xlabel(r'$\varepsilon$', fontsize=13)
    axes[2].axhline(0, color='gray', lw=0.5)
    # Mark critical energy
    for ax in axes:
        ax.axvline(eps_c, color='red', ls=':', lw=1, alpha=0.5)
        ax.legend(fontsize=10, frameon=False, loc='best')
    
    fig.suptitle(
        r'Quartic model via parametric coarea'+'\n'
        + rf'$J={J},\ h={h},\ K={K}$',
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    outp = f'quartic_K{K}_param.png'
    plt.savefig(outp, dpi=140)
    print(f"Saved plot: {outp}")
