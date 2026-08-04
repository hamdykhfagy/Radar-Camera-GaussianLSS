#!/usr/bin/env python3
"""
Interactive visualization: Depth Bin Distribution → 3D Gaussian.

Mirrors the exact math used in GaussianLSS/model/GaussianLSS.py:

  Bins (line 57-68):
    interval = (depth_max - depth_start) / depth_num
    intervals[0] = depth_start
    bin_edges   = cumsum(intervals)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

  3D sample points (line 237):
    P_i = z_i * K⁻¹ @ [u, v, 1]     (in camera frame)

  Mean (line 78):
    μ = Σ p_i * P_i

  Covariance (lines 80-83):
    Σ = (etol² / 9) * Σ p_i * (μ − P_i)(μ − P_i)ᵀ

Controls
--------
u, v          — pixel to shoot the ray through
Peak bin      — bin index with highest logit
σ (bins)      — width of the Gaussian logit profile
Temperature   — softmax temperature (high → flat dist, small ellipsoid)
Error tol.    — model's error_tolerance scale factor
"""

import sys
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 – registers 3D projection

# ── GaussianLSS defaults (config/model/GaussianLSSModel.yaml) ─────────────────
DEPTH_START = 1.0
DEPTH_MAX   = 61.0
DEPTH_NUM   = 64
IMG_H, IMG_W = 224, 480

# ── Colour palette ─────────────────────────────────────────────────────────────
BG      = '#161b22'
BG_FIG  = '#0d1117'
GRID_C  = '#21262d'
SPINE_C = '#30363d'
TEXT_C  = '#c9d1d9'
DIM_C   = '#8b949e'
BLUE    = '#58a6ff'
RED     = '#f78166'
ORANGE  = '#ffa657'
GREEN   = '#3fb950'
TRACK_C = '#30363d'

# ──────────────────────────────────────────────────────────────────────────────
# Core geometry
# ──────────────────────────────────────────────────────────────────────────────

def make_bins(depth_start=DEPTH_START, depth_max=DEPTH_MAX, depth_num=DEPTH_NUM):
    """Replica of GaussianLSS.init_bin_centers()."""
    interval  = (depth_max - depth_start) / depth_num
    intervals = np.full(depth_num + 1, interval, dtype=np.float64)
    intervals[0] = depth_start
    edges   = np.cumsum(intervals)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def make_K(fov_deg=70.0, img_h=IMG_H, img_w=IMG_W):
    """Pinhole camera intrinsics matching approximate NuScenes front camera."""
    fx = img_w / (2.0 * np.tan(np.radians(fov_deg / 2.0)))
    return np.array([[fx,  0.0, img_w / 2.0],
                     [0.0, fx,  img_h / 2.0],
                     [0.0, 0.0, 1.0         ]], dtype=np.float64)


def ray_samples(u, v, bin_centers, K):
    """
    3D sample points in camera frame for a pixel (u, v) at each depth bin.
    P_i = z_i * K⁻¹ @ [u, v, 1]   →  shape (D, 3).

    Camera axes: X right, Y down, Z into scene (depth).
    """
    d = np.linalg.inv(K) @ np.array([u, v, 1.0])   # unnormalized direction (3,)
    return np.outer(bin_centers, d)                  # (D, 3)


# ──────────────────────────────────────────────────────────────────────────────
# Distribution
# ──────────────────────────────────────────────────────────────────────────────

def compute_probs(peak_bin, sigma_bins, temperature):
    """Gaussian-shaped logits passed through softmax at given temperature."""
    x      = np.arange(DEPTH_NUM, dtype=np.float64)
    logits = -0.5 * ((x - peak_bin) / max(sigma_bins, 0.3)) ** 2
    logits /= max(temperature, 0.01)
    logits -= logits.max()
    p = np.exp(logits)
    return p / p.sum()


# ──────────────────────────────────────────────────────────────────────────────
# 3D Gaussian
# ──────────────────────────────────────────────────────────────────────────────

def compute_gaussian(pts3d, probs, error_tol):
    """
    Exact replica of GaussianLSS.pred_depth() lines 78-83.
    Returns (mean (3,), cov (3,3)).
    """
    mu   = probs @ pts3d                                  # (3,)
    dlt  = pts3d - mu                                     # (D, 3)
    cov  = np.einsum('i,ij,ik->jk', probs, dlt, dlt)     # (3, 3)
    cov *= (error_tol ** 2) / 9.0
    return mu, cov


def ellipsoid_mesh(mu, cov, n_std=2.0, n=36, vis_reg=0.12):
    """
    Surface of the 3D covariance ellipsoid at n_std standard deviations.

    vis_reg: small isotropic regularisation added *for visualisation only*
             (the model's covariance is rank-1 along the ray, so the true
              ellipsoid degenerates to a line segment — reg makes it visible).
    """
    cov_v = cov + vis_reg * np.eye(3)
    vals, vecs = np.linalg.eigh(cov_v)
    vals = np.maximum(vals, 1e-9)
    radii = n_std * np.sqrt(vals)

    u = np.linspace(0.0, 2.0 * np.pi, n)
    v = np.linspace(0.0,       np.pi, n)
    sphere = np.stack([
        np.outer(np.cos(u), np.sin(v)),
        np.outer(np.sin(u), np.sin(v)),
        np.outer(np.ones(n), np.cos(v)),
    ], axis=-1)                          # (n, n, 3)

    pts = (sphere * radii) @ vecs.T + mu # rotate, scale, translate
    return pts[..., 0], pts[..., 1], pts[..., 2]


# ──────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ──────────────────────────────────────────────────────────────────────────────

def _style_2d(ax, title, xlabel='', ylabel=''):
    ax.set_facecolor(BG)
    ax.set_title(title, color=TEXT_C, fontsize=9, pad=5)
    ax.set_xlabel(xlabel, color=TEXT_C, fontsize=8)
    ax.set_ylabel(ylabel, color=TEXT_C, fontsize=8)
    ax.tick_params(colors=DIM_C, labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE_C)


def _style_3d(ax):
    ax.set_facecolor(BG)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor(SPINE_C)
    ax.tick_params(colors=DIM_C, labelsize=6)
    for attr in ('xaxis', 'yaxis', 'zaxis'):
        getattr(ax, attr).label.set_color(TEXT_C)
        getattr(ax, attr).label.set_fontsize(7)


def _make_slider(fig, rect, label, vmin, vmax, vinit, color):
    ax_s = fig.add_axes(rect, facecolor=GRID_C)
    sl   = Slider(ax_s, label, vmin, vmax, valinit=vinit,
                  color=color, track_color=TRACK_C)
    sl.label.set_color(TEXT_C);   sl.label.set_fontsize(8)
    sl.valtext.set_color(TEXT_C); sl.valtext.set_fontsize(8)
    return sl


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    bin_edges, bin_centers = make_bins()
    K   = make_K()
    D   = DEPTH_NUM
    bw  = (DEPTH_MAX - DEPTH_START) / D  # bar width

    # ── Figure layout ─────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(19, 10), facecolor=BG_FIG)
    fig.suptitle(
        'Depth Bin Distribution  →  3D Gaussian  ·  GaussianLSS',
        color=TEXT_C, fontsize=13, fontweight='bold', y=0.99,
    )

    gs_top = gridspec.GridSpec(1, 2, figure=fig,
                               left=0.04, right=0.97,
                               top=0.94, bottom=0.44, wspace=0.28)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig,
                               left=0.04, right=0.97,
                               top=0.40, bottom=0.19, wspace=0.28)

    ax3d  = fig.add_subplot(gs_top[0], projection='3d')
    ax_ip = fig.add_subplot(gs_top[1])   # image plane
    ax_pd = fig.add_subplot(gs_bot[0])   # probability distribution
    ax_cv = fig.add_subplot(gs_bot[1])   # covariance heatmap

    # ── Sliders (2 rows × 3 columns) ──────────────────────────────────────────
    #   row 0: u, v, peak_bin      (y = 0.12)
    #   row 1: sigma, temp, etol   (y = 0.04)
    SL_SPECS = [
        # label           vmin   vmax    vinit    colour
        ('u  [px]',          0, IMG_W, IMG_W//2, BLUE),
        ('v  [px]',          0, IMG_H, IMG_H//2, BLUE),
        ('Peak bin',         0,  D-1,     D//2,  RED),
        ('σ  (bins)',       0.3,   20,        5,  RED),
        ('Temperature',     0.1,    4,        1,  ORANGE),
        ('Error tol.',     0.05,    2,      0.5,  GREEN),
    ]
    sliders = []
    for i, (lbl, vmin, vmax, vinit, col) in enumerate(SL_SPECS):
        row, c = divmod(i, 3)
        rect = [0.05 + c * 0.31, 0.12 - row * 0.08, 0.25, 0.025]
        sliders.append(_make_slider(fig, rect, lbl, vmin, vmax, vinit, col))

    sl_u, sl_v, sl_peak, sl_sigma, sl_temp, sl_etol = sliders

    # ── Legend note ───────────────────────────────────────────────────────────
    fig.text(0.97, 0.145,
             '* Ellipsoid regularised (+0.12·I) for visibility\n'
             '  (true covariance is rank-1 along the ray)',
             color=DIM_C, fontsize=6.5, ha='right', va='top',
             style='italic')

    # ── Draw callback ─────────────────────────────────────────────────────────
    def redraw(_=None):
        u     = float(sl_u.val)
        v     = float(sl_v.val)
        peak  = float(sl_peak.val)
        sigma = float(sl_sigma.val)
        temp  = float(sl_temp.val)
        etol  = float(sl_etol.val)

        # ── Core computation ──────────────────────────────────────────────────
        probs        = compute_probs(peak, sigma, temp)        # (D,)
        pts3d        = ray_samples(u, v, bin_centers, K)       # (D, 3)
        mu, cov      = compute_gaussian(pts3d, probs, etol)

        pk_idx  = int(np.clip(round(peak), 0, D - 1))
        pk_d    = bin_centers[pk_idx]
        mu_d    = float(probs @ bin_centers)
        std_d   = float(np.sqrt(probs @ (bin_centers - mu_d) ** 2))
        evals   = np.sort(np.linalg.eigvalsh(cov))[::-1]      # descending

        # ── 3D axes ───────────────────────────────────────────────────────────
        ax3d.cla()
        _style_3d(ax3d)

        # Camera frustum corners (faint grey)
        for pu, pv in [(0, 0), (IMG_W, 0), (IMG_W, IMG_H), (0, IMG_H)]:
            fr = ray_samples(pu, pv, bin_centers[[-1]], K)[0]
            ax3d.plot([0, fr[0]], [0, fr[1]], [0, fr[2]],
                      color='#21262d', lw=0.7, alpha=0.7)

        # Ray from camera to far bin
        far = pts3d[-1]
        ax3d.plot([0, far[0]], [0, far[1]], [0, far[2]],
                  '--', color='#484f58', lw=1.5, alpha=0.9, label='Ray')

        # Depth bin sample points, sized and coloured by probability
        sizes  = 12 + 100 * probs / probs.max()
        ax3d.scatter(pts3d[:, 0], pts3d[:, 1], pts3d[:, 2],
                     c=probs, cmap='YlOrRd', s=sizes,
                     vmin=0, vmax=probs.max(), zorder=4,
                     depthshade=True, label='Depth bin samples')

        # Covariance ellipsoid (visualisation-regularised)
        try:
            X, Y, Z = ellipsoid_mesh(mu, cov)
            ax3d.plot_surface(X, Y, Z, alpha=0.18, color=BLUE,
                              linewidth=0, antialiased=True)
            ax3d.plot_wireframe(X, Y, Z, color=BLUE,
                                lw=0.35, alpha=0.30,
                                rstride=4, cstride=4)
        except Exception:
            pass

        # Mean
        ax3d.scatter(*mu, color=BLUE, s=200, marker='*', zorder=6,
                     edgecolors='white', linewidths=0.6, label='Mean μ')

        # Peak bin
        ax3d.scatter(*pts3d[pk_idx], color=RED, s=120, marker='D', zorder=7,
                     edgecolors='white', linewidths=0.4, label='Peak bin')

        # Camera origin
        ax3d.scatter(0, 0, 0, color=GREEN, s=100, marker='^',
                     zorder=8, label='Camera')

        # Draw line from camera to mean with depth annotation
        ax3d.plot([0, mu[0]], [0, mu[1]], [0, mu[2]],
                  color=BLUE, lw=0.8, alpha=0.5, ls=':')

        # Axis limits
        pad  = 1.5
        xs   = np.concatenate([pts3d[:, 0], [mu[0], 0]])
        ys   = np.concatenate([pts3d[:, 1], [mu[1], 0]])
        zs   = np.concatenate([pts3d[:, 2], [mu[2], 0]])
        ax3d.set_xlim(xs.min() - pad, xs.max() + pad)
        ax3d.set_ylim(ys.min() - pad, ys.max() + pad)
        ax3d.set_zlim(zs.min() - pad, zs.max() + pad)
        ax3d.set_xlabel('X  [m] (right)')
        ax3d.set_ylabel('Y  [m] (down)')
        ax3d.set_zlabel('Z  [m] (depth)')
        ax3d.set_title(
            f'3D view  ·  μ_z = {mu_d:.1f} m   σ_z = {std_d:.2f} m',
            color=TEXT_C, fontsize=9, pad=4,
        )
        ax3d.legend(loc='upper left', fontsize=6,
                    facecolor=GRID_C, labelcolor=TEXT_C,
                    edgecolor=SPINE_C, framealpha=0.85)

        # ── Image plane ───────────────────────────────────────────────────────
        ax_ip.cla()
        _style_2d(ax_ip, f'Image Plane  ·  ({u:.0f}, {v:.0f})',
                  'u  [px]', 'v  [px]')
        ax_ip.set_xlim(0, IMG_W)
        ax_ip.set_ylim(IMG_H, 0)
        ax_ip.set_aspect('equal')

        # Grid
        for gx in range(0, IMG_W + 1, 80):
            ax_ip.axvline(gx, color=GRID_C, lw=0.5)
        for gy in range(0, IMG_H + 1, 56):
            ax_ip.axhline(gy, color=GRID_C, lw=0.5)

        # Cross-hairs
        ax_ip.axvline(u, color=RED, ls='--', alpha=0.25, lw=0.8)
        ax_ip.axhline(v, color=RED, ls='--', alpha=0.25, lw=0.8)

        # Selected pixel
        ax_ip.scatter([u], [v], color=RED, s=160,
                      marker='x', linewidths=2.8, zorder=5)

        # Principal point
        cx, cy = K[0, 2], K[1, 2]
        ax_ip.scatter([cx], [cy], color=ORANGE, s=80,
                      marker='+', linewidths=2.2, zorder=4)

        # Arrow: principal point → pixel
        dx, dy = u - cx, v - cy
        ax_ip.annotate(
            '', xy=(u, v), xytext=(cx, cy),
            arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.5, alpha=0.7),
        )

        # Ray angle annotation
        d_vec   = np.linalg.inv(K) @ np.array([u, v, 1.0])
        theta_x = np.degrees(np.arctan2(d_vec[0], d_vec[2]))
        theta_y = np.degrees(np.arctan2(d_vec[1], d_vec[2]))
        ax_ip.text(5, IMG_H - 8,
                   f'θ_x={theta_x:+.1f}°   θ_y={theta_y:+.1f}°\n'
                   f'Peak depth: {pk_d:.1f} m   Mean: {mu_d:.1f} m',
                   color=DIM_C, fontsize=7, va='bottom')

        # ── Probability distribution ──────────────────────────────────────────
        ax_pd.cla()
        _style_2d(ax_pd, 'Depth Bin Distribution', 'Depth  [m]', 'Probability')

        bar_c = plt.cm.YlOrRd(probs / probs.max())
        ax_pd.bar(bin_centers, probs, width=bw * 0.92,
                  color=bar_c, edgecolor='none', alpha=0.90, zorder=3)

        # Bin edges every 8 bins
        for e in bin_edges[::8]:
            ax_pd.axvline(e, color='#484f58', lw=0.5, alpha=0.5, zorder=2)

        # Peak and mean lines
        ax_pd.axvline(pk_d, color=RED, lw=1.6, ls='--', zorder=4,
                      label=f'Peak: {pk_d:.1f} m')
        ax_pd.axvline(mu_d, color=BLUE, lw=1.6, ls='-', zorder=4,
                      label=f'Mean: {mu_d:.1f} m')

        # ±1σ shading
        ax_pd.axvspan(mu_d - std_d, mu_d + std_d,
                      alpha=0.12, color=BLUE, zorder=2)
        ax_pd.text(min(mu_d + std_d + 0.4, DEPTH_MAX - 2), probs.max() * 1.05,
                   f'±σ = {std_d:.2f} m',
                   color=BLUE, fontsize=7, va='top')

        # Entropy
        ent = float(-np.sum(probs * np.log(probs + 1e-12)))
        ax_pd.text(DEPTH_MAX - 0.5, probs.max() * 1.05,
                   f'H = {ent:.2f} nats',
                   color=DIM_C, fontsize=7, va='top', ha='right')

        ax_pd.set_xlim(DEPTH_START, DEPTH_MAX)
        ax_pd.set_ylim(0, probs.max() * 1.30)
        ax_pd.legend(fontsize=7, facecolor=GRID_C,
                     labelcolor=TEXT_C, edgecolor=SPINE_C, framealpha=0.9)

        # ── Covariance heatmap ────────────────────────────────────────────────
        ax_cv.cla()
        _style_2d(ax_cv, '')

        vmax = np.abs(cov).max() if np.abs(cov).max() > 1e-10 else 1.0
        im   = ax_cv.imshow(cov, cmap='coolwarm', aspect='equal',
                            interpolation='nearest', vmin=-vmax, vmax=vmax)

        for i in range(3):
            for j in range(3):
                val  = cov[i, j]
                dark = abs(val) / vmax > 0.45
                ax_cv.text(j, i, f'{val:.4f}',
                           ha='center', va='center', fontsize=8,
                           fontweight='bold',
                           color='white' if dark else TEXT_C)

        ax_cv.set_xticks([0, 1, 2])
        ax_cv.set_xticklabels(['X', 'Y', 'Z'], color=TEXT_C, fontsize=9)
        ax_cv.set_yticks([0, 1, 2])
        ax_cv.set_yticklabels(['X', 'Y', 'Z'], color=TEXT_C, fontsize=9)

        # Eigenvalue summary and upper-triangular storage (as model stores it)
        eig_str   = '  '.join(f'λ{k+1}={max(e,0):.4f}' for k, e in enumerate(evals))
        scale_str = f'scale = tol²/9 = {etol:.2f}²/9 = {(etol**2/9):.4f}'
        # Upper-triangular 6-element vector stored by model
        ut = [cov[0,0], cov[0,1], cov[0,2], cov[1,1], cov[1,2], cov[2,2]]
        ut_str = '[' + ', '.join(f'{x:.3f}' for x in ut) + ']'
        ax_cv.set_title(
            f'Covariance Σ  ·  {scale_str}\n'
            f'{eig_str}\n'
            f'Stored (upper-tri): {ut_str}',
            color=TEXT_C, fontsize=7.5, pad=6,
        )

        fig.canvas.draw_idle()

    # ── Wire up sliders ───────────────────────────────────────────────────────
    for sl in sliders:
        sl.on_changed(redraw)

    redraw()
    plt.show()


if __name__ == '__main__':
    main()
