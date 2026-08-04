"""
3D Gaussian, Covariance Matrix, and Ellipsoid Simulation
=========================================================

This script demonstrates the geometric relationship between:
  1. A 3x3 covariance matrix
  2. The ellipsoid it defines (via eigendecomposition)
  3. Samples drawn from the corresponding 3D Gaussian distribution

Key idea:
  For a covariance matrix Σ with eigendecomposition Σ = R · Λ · R^T,
  the eigenvectors (columns of R) give the ellipsoid's principal axes,
  and the square roots of eigenvalues give the axis lengths (std devs).
  The 1-sigma ellipsoid is the level set { x : x^T Σ^-1 x = 1 }.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# ---------------------------------------------------------------------------
# Helper: 3D arrow for principal axes
# ---------------------------------------------------------------------------
class Arrow3D(FancyArrowPatch):
    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)


# ---------------------------------------------------------------------------
# Build a covariance matrix from desired std-devs and a rotation
# ---------------------------------------------------------------------------
def make_covariance(std_devs, euler_angles_deg):
    """
    Construct Σ = R · diag(std_devs^2) · R^T.

    std_devs        : (3,) array – std-dev along each principal axis
    euler_angles_deg: (3,) array – rotations (deg) around x, y, z
    """
    ax, ay, az = np.deg2rad(euler_angles_deg)

    Rx = np.array([[1, 0, 0],
                   [0, np.cos(ax), -np.sin(ax)],
                   [0, np.sin(ax),  np.cos(ax)]])
    Ry = np.array([[ np.cos(ay), 0, np.sin(ay)],
                   [ 0,          1, 0],
                   [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0],
                   [np.sin(az),  np.cos(az), 0],
                   [0,           0,          1]])

    R = Rz @ Ry @ Rx
    Lambda = np.diag(np.array(std_devs) ** 2)
    Sigma = R @ Lambda @ R.T
    return Sigma, R


# ---------------------------------------------------------------------------
# Compute ellipsoid surface points from a covariance matrix
# ---------------------------------------------------------------------------
def ellipsoid_surface(mean, Sigma, n_sigma=1.0, resolution=40):
    """
    Returns x, y, z grids on the surface of the n-sigma ellipsoid
    defined by Σ.  Uses eigendecomposition: axes = √λ_i along eigenvectors.
    """
    # Eigendecomposition (Σ is symmetric PSD)
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    # Guard against tiny negative numerical eigenvalues
    eigvals = np.clip(eigvals, 0, None)
    radii = n_sigma * np.sqrt(eigvals)

    # Unit sphere
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi, resolution)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))

    # Scale by radii, then rotate by eigenvectors, then translate
    pts = np.stack([x, y, z], axis=-1)            # (res, res, 3)
    pts = pts * radii                              # scale each axis
    pts = pts @ eigvecs.T                          # rotate into world frame
    pts = pts + mean                               # translate to mean

    return pts[..., 0], pts[..., 1], pts[..., 2], eigvals, eigvecs


# ---------------------------------------------------------------------------
# Mahalanobis distance (used to color samples)
# ---------------------------------------------------------------------------
def mahalanobis(samples, mean, Sigma):
    diff = samples - mean
    inv = np.linalg.inv(Sigma)
    return np.sqrt(np.einsum('ij,jk,ik->i', diff, inv, diff))


# ---------------------------------------------------------------------------
# Main demonstration
# ---------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(seed=7)

    # ----- Define the Gaussian -----------------------------------------------
    mean = np.array([0.0, 0.0, 0.0])
    std_devs = [3.0, 1.5, 0.8]              # principal-axis std devs
    euler = [25, 40, 15]                    # rotation (degrees, x-y-z)

    Sigma, R_true = make_covariance(std_devs, euler)

    print("=" * 60)
    print("Covariance matrix Σ:")
    print(Sigma)
    print("\nEigenvalues  (variances along principal axes):")
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    print(eigvals)
    print("\n√eigenvalues (std devs along principal axes):")
    print(np.sqrt(eigvals))
    print("\nEigenvectors (columns = principal directions):")
    print(eigvecs)
    print("=" * 60)

    # ----- Sample from the Gaussian ------------------------------------------
    n_samples = 2000
    samples = rng.multivariate_normal(mean, Sigma, size=n_samples)
    md = mahalanobis(samples, mean, Sigma)

    # ----- Figure with 3 panels ---------------------------------------------
    fig = plt.figure(figsize=(18, 6))

    # ---------- Panel 1: Bare ellipsoid + principal axes --------------------
    ax1 = fig.add_subplot(131, projection='3d')
    xs, ys, zs, evals, evecs = ellipsoid_surface(mean, Sigma, n_sigma=1.0)
    ax1.plot_surface(xs, ys, zs, alpha=0.35, color='steelblue',
                     edgecolor='navy', linewidth=0.2)

    # Draw principal axes
    colors = ['crimson', 'forestgreen', 'darkorange']
    for i in range(3):
        length = np.sqrt(evals[i])
        direction = evecs[:, i] * length
        arrow = Arrow3D(
            [mean[0], mean[0] + direction[0]],
            [mean[1], mean[1] + direction[1]],
            [mean[2], mean[2] + direction[2]],
            mutation_scale=15, lw=2.5, arrowstyle='-|>', color=colors[i],
            label=f'axis {i+1} (σ={length:.2f})'
        )
        ax1.add_artist(arrow)

    ax1.set_title('1σ Ellipsoid from Σ\n(axes = √λ · eigenvectors)',
                  fontsize=11)
    _set_equal_3d(ax1, xs, ys, zs)

    # ---------- Panel 2: Gaussian samples + ellipsoid -----------------------
    ax2 = fig.add_subplot(132, projection='3d')
    sc = ax2.scatter(samples[:, 0], samples[:, 1], samples[:, 2],
                     c=md, cmap='viridis', s=6, alpha=0.55)
    xs1, ys1, zs1, *_ = ellipsoid_surface(mean, Sigma, n_sigma=1.0)
    ax2.plot_surface(xs1, ys1, zs1, alpha=0.15, color='red')
    ax2.set_title(f'{n_samples} samples from N(0, Σ)\n(color = Mahalanobis dist.)',
                  fontsize=11)
    fig.colorbar(sc, ax=ax2, shrink=0.6, label='√(xᵀΣ⁻¹x)')
    _set_equal_3d(ax2, samples[:, 0], samples[:, 1], samples[:, 2])

    # ---------- Panel 3: Nested confidence ellipsoids -----------------------
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.scatter(samples[:, 0], samples[:, 1], samples[:, 2],
                c='gray', s=4, alpha=0.25)

    # 1σ, 2σ, 3σ shells -- contain ~19.9%, 73.9%, 97.1% of mass in 3D
    sigma_levels = [(1.0, 'limegreen', 0.25, '1σ (~19.9%)'),
                    (2.0, 'orange',    0.15, '2σ (~73.9%)'),
                    (3.0, 'red',       0.08, '3σ (~97.1%)')]
    for n_sig, color, alpha, label in sigma_levels:
        xs_n, ys_n, zs_n, *_ = ellipsoid_surface(mean, Sigma, n_sigma=n_sig)
        ax3.plot_surface(xs_n, ys_n, zs_n, alpha=alpha, color=color,
                         linewidth=0, label=label)

    # Empirical containment check
    print("\nEmpirical containment vs. theory:")
    for n_sig, _, _, label in sigma_levels:
        inside = np.mean(md <= n_sig) * 100
        print(f"  {label:<14}  empirical: {inside:5.1f}%")

    ax3.set_title('1σ, 2σ, 3σ confidence ellipsoids', fontsize=11)
    _set_equal_3d(ax3, samples[:, 0], samples[:, 1], samples[:, 2])

    plt.tight_layout()
    out_path = 'gaussian_ellipsoid_sim.png'
    plt.savefig(out_path, dpi=130, bbox_inches='tight')
    print(f"\nSaved figure to: {out_path}")
    plt.show()


def interactive_main():
    from matplotlib.widgets import Slider

    mean = np.array([0.0, 0.0, 0.0])
    Sigma0, _ = make_covariance([3.0, 1.5, 0.8], [0.0, 0.0, 0.0])
    s11_0, s22_0, s33_0 = Sigma0[0, 0], Sigma0[1, 1], Sigma0[2, 2]
    s12_0, s13_0, s23_0 = Sigma0[0, 1], Sigma0[0, 2], Sigma0[1, 2]

    fig = plt.figure(figsize=(9, 10))
    ax3d = fig.add_axes([0.05, 0.42, 0.90, 0.55], projection='3d')

    slider_specs = [
        ('σ₁₁', 0.01, 9.0, s11_0),
        ('σ₂₂', 0.01, 9.0, s22_0),
        ('σ₃₃', 0.01, 9.0, s33_0),
        ('σ₁₂', -5.0, 5.0, s12_0),
        ('σ₁₃', -5.0, 5.0, s13_0),
        ('σ₂₃', -5.0, 5.0, s23_0),
    ]
    sliders = []
    for i, (label, vmin, vmax, vinit) in enumerate(slider_specs):
        ax_s = fig.add_axes([0.18, 0.355 - i * 0.045, 0.67, 0.025])
        sliders.append(Slider(ax_s, label, vmin, vmax, valinit=vinit))

    mat_text    = fig.text(0.05, 0.005, '', fontsize=8, family='monospace', va='bottom')
    status_text = fig.text(0.50, 0.405, '', fontsize=9, color='red', ha='center', va='bottom')

    def _fmt(S):
        lines = ['Σ =']
        for row in S:
            lines.append('  [' + '  '.join(f'{v:8.3f}' for v in row) + ']')
        return '\n'.join(lines)

    def build_sigma():
        s11, s22, s33 = sliders[0].val, sliders[1].val, sliders[2].val
        s12, s13, s23 = sliders[3].val, sliders[4].val, sliders[5].val
        return np.array([[s11, s12, s13],
                         [s12, s22, s23],
                         [s13, s23, s33]])

    def project_psd(S):
        eigvals, eigvecs = np.linalg.eigh(S)
        if np.all(eigvals >= 0):
            return S, True
        return eigvecs @ np.diag(np.clip(eigvals, 0, None)) @ eigvecs.T, False

    def redraw():
        S_raw = build_sigma()
        S, is_psd = project_psd(S_raw)
        ax3d.cla()
        xs, ys, zs, evals, evecs = ellipsoid_surface(mean, S, n_sigma=1.0)
        ax3d.plot_surface(xs, ys, zs, alpha=0.35, color='steelblue',
                          edgecolor='navy', linewidth=0.2)
        colors = ['crimson', 'forestgreen', 'darkorange']
        for i in range(3):
            length = np.sqrt(evals[i])
            direction = evecs[:, i] * length
            arrow = Arrow3D(
                [mean[0], mean[0] + direction[0]],
                [mean[1], mean[1] + direction[1]],
                [mean[2], mean[2] + direction[2]],
                mutation_scale=15, lw=2.5, arrowstyle='-|>', color=colors[i]
            )
            ax3d.add_artist(arrow)
        lim = 4.0
        ax3d.set_xlim(-lim, lim); ax3d.set_ylim(-lim, lim); ax3d.set_zlim(-lim, lim)
        ax3d.set_xlabel('x'); ax3d.set_ylabel('y'); ax3d.set_zlabel('z')
        ax3d.set_title('1σ Ellipsoid  —  live covariance editor', fontsize=10)
        status_text.set_text('' if is_psd else 'Not PSD — negative eigenvalues clamped to 0')
        mat_text.set_text(_fmt(S_raw))
        fig.canvas.draw_idle()

    redraw()

    for s in sliders:
        s.on_changed(lambda _: redraw())

    plt.show()


def _set_equal_3d(ax, X, Y, Z):
    """Make 3D axes share scale so the ellipsoid isn't distorted."""
    max_range = np.array([X.max() - X.min(),
                          Y.max() - Y.min(),
                          Z.max() - Z.min()]).max() / 2.0
    mid = [(X.max() + X.min()) / 2,
           (Y.max() + Y.min()) / 2,
           (Z.max() + Z.min()) / 2]
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')


if __name__ == '__main__':
    interactive_main()
