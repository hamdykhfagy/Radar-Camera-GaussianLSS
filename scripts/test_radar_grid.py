"""W2: mechanical assertions on the radar grid convention. No dataset required.

Grid orientation is the most expensive bug available in this week's work: a
transposed or flipped radar map is invisible in the loss, trains happily, and
costs a full run to discover. The overlays and the null-based alignment check in
check_radar_loader.py would both catch it, but only statistically, only after
loading real data, and only by reporting "alignment is poor" rather than saying
which axis is wrong.

These checks are deterministic, need no nuScenes, and run in milliseconds. They
are the first thing to run after touching rasterize() or the BEV config.

The important one is check_grid_convention: rather than asserting arithmetic I
worked out by hand -- which would only prove rasterize() still agrees with my
own earlier reasoning -- it asserts rasterize() agrees with the *model's* grid,
derived from get_view_matrix and the draw_polygon(pts[1], pts[0]) call that
renders the GT masks. If either side ever drifts, this fails.

    python scripts/test_radar_grid.py
"""
import sys
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parent.parent / 'GaussianLSS'
sys.path.insert(0, str(PACKAGE))

from GaussianLSS.data.common import get_view_matrix  # noqa: E402
from GaussianLSS.data.radar import (  # noqa: E402
    CACHE, bev_config, bounds_from_bev_config, normalize, rasterize,
)

# Read from config/data/nuscenes.yaml, never transcribed: this suite exists to
# catch the grid drifting, so it must not carry its own copy of the grid.
BEV = bev_config()
BOUNDS, RESOLUTION = bounds_from_bev_config(BEV)


def make_points(xy, rcs=10.0, vx=0.0, vy=0.0):
    """(5, N) in the CACHE row layout, at the given ego-frame (x, y) metres."""
    xy = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    points = np.zeros((5, len(xy)), dtype=np.float32)
    points[CACHE.x], points[CACHE.y] = xy[:, 0], xy[:, 1]
    points[CACHE.rcs] = rcs
    points[CACHE.vx], points[CACHE.vy] = vx, vy
    return points


def occupied_cell(x, y):
    """The single cell rasterize() puts a point at. Fails loudly if not exactly one."""
    bev = rasterize(make_points([(x, y)]), np.zeros(1, dtype=np.float32), BOUNDS, RESOLUTION, layout=CACHE)
    rows, cols = np.nonzero(bev[0])
    assert len(rows) == 1, f'expected one occupied cell for ({x}, {y}), got {len(rows)}'
    return int(rows[0]), int(cols[0])


def model_cell(x, y):
    """The same point through the model's own path to a grid index.

    get_view_matrix maps ego (x, y) to homogeneous (u, v); transforms.py then
    calls draw_polygon(pts[1], pts[0]), i.e. rows come from v and cols from u.
    """
    view = get_view_matrix(**BEV)
    u, v, _ = view @ np.array([x, y, 1.0])
    # Clipped the way rasterize() clips, so an exact grid-corner probe compares
    # the mapping rather than the two clipping styles.
    return (int(np.clip(np.floor(v), 0, BEV['h'] - 1)),
            int(np.clip(np.floor(u), 0, BEV['w'] - 1)))


def check_grid_convention():
    """rasterize() must land on the same cell the GT rendering path would."""
    # Fractions of the extent, not metres: the grid is read from the config, so
    # the probes have to scale with it or a legitimate config change fails here
    # for the wrong reason.
    x_min, x_max, y_min, y_max = BOUNDS
    fractions = [(0.2, 0.0), (0.0, 0.2), (0.2, 0.4), (-0.6, 0.0), (0.0, -0.5),
                 (0.666, -0.254), (-0.025, 0.898), (0.999, 0.999), (-1.0, -1.0)]
    probes = [(fx * x_max, fy * y_max) for fx, fy in fractions]
    bad = [(x, y, occupied_cell(x, y), model_cell(x, y))
           for x, y in probes if occupied_cell(x, y) != model_cell(x, y)]
    detail = ('all agree' if not bad else
              '; '.join(f'({x},{y}) radar {r} vs model {m}' for x, y, r, m in bad))
    return not bad, f'{len(probes)} probe points vs get_view_matrix: {detail}'


def check_known_cells():
    """Explicit indices, so a matching pair of drifting conventions still fails.

    check_grid_convention compares two implementations; if both were changed the
    same wrong way it would still pass. These constants are derived from the
    physical meaning: x is forward, y is left, and both decrease down/right.
    """
    # Written out from the physical convention -- x forward, y left, both
    # decreasing down and right -- rather than copied from rasterize() or
    # get_view_matrix. Scaled by the config so a deliberate grid change does not
    # produce a spurious failure, while a resolution that drifts inside
    # rasterize() still does.
    rows_per_m = BEV['h'] / BEV['h_meters']
    cols_per_m = BEV['w'] / BEV['w_meters']
    centre_row, centre_col = BEV['h'] / 2, BEV['w'] / 2
    expect = lambda x, y: (int(centre_row - x * rows_per_m),   # noqa: E731
                           int(centre_col - y * cols_per_m))

    x_max, y_max = BOUNDS[1], BOUNDS[3]
    probes = [(0.2 * x_max, 0.0),          # straight ahead: same column, further up
              (0.0, 0.2 * y_max),          # to the left: same row, further left
              (0.2 * x_max, 0.4 * y_max),  # asymmetric -- catches an x/y transposition
              (-0.6 * x_max, 0.0)]         # behind the ego
    bad = [(xy, occupied_cell(*xy), expect(*xy)) for xy in probes
           if occupied_cell(*xy) != expect(*xy)]
    centre = centre_row

    # Semantics, stated separately from the arithmetic.
    forward_row, _ = occupied_cell(10, 0)
    _, left_col = occupied_cell(0, 10)
    semantics = forward_row < centre and left_col < centre
    detail = ('forward is up the image, left is left' if not bad and semantics
              else '; '.join(f'{xy} -> {got}, expected {want}' for xy, got, want in bad)
              or 'orientation semantics wrong')
    return (not bad and semantics), detail


def check_aggregation():
    """The documented rules when several returns share one cell."""
    # Four points inside one 0.5 m cell, with distinct values per channel.
    # Cell (80, 100) covers x in (9.5, 10.0] and y in (-0.5, 0.0].
    xy = [(9.7, -0.1), (9.75, -0.2), (9.8, -0.3), (9.85, -0.4)]
    points = make_points(xy)
    points[CACHE.rcs] = [1.0, 9.0, 5.0, -3.0]      # max  -> 9
    points[CACHE.vx] = [1.0, 2.0, 3.0, 4.0]        # mean -> 2.5
    points[CACHE.vy] = [0.0, 0.0, 2.0, 2.0]        # mean -> 1.0
    times = np.array([0.3, 0.1, 0.4, 0.2], dtype=np.float32)   # min -> 0.1

    bev = rasterize(points, times, BOUNDS, RESOLUTION, layout=CACHE)
    r, c = np.nonzero(bev[0])
    if len(r) != 1:
        return False, f'expected the four points to share one cell, got {len(r)}'
    got = [float(bev[k][r[0], c[0]]) for k in range(5)]
    want = [4.0, 9.0, 2.5, 1.0, 0.1]
    ok = np.allclose(got, want, atol=1e-6)
    names = ['count', 'rcs(max)', 'vx(mean)', 'vy(mean)', 'lag(min)']
    return ok, ('count/max/mean/mean/min as documented' if ok else
                '; '.join(f'{n} {g:.3f} != {w:.3f}' for n, g, w in zip(names, got, want)))


def check_out_of_bounds():
    """Points beyond the grid are dropped, not wrapped or clamped onto an edge."""
    x_min, x_max, y_min, y_max = BOUNDS
    far = make_points([(x_max * 1.6, 0.0), (0.0, y_min * 2.4), (x_min - RESOLUTION, 0.0)])
    bev = rasterize(far, np.zeros(3, dtype=np.float32), BOUNDS, RESOLUTION, layout=CACHE)
    empty = not bev[0].any()
    # x_max itself is excluded (half-open interval), x_min included.
    hi = rasterize(make_points([(x_max, 0.0)]), np.zeros(1, dtype=np.float32), BOUNDS, RESOLUTION, layout=CACHE)
    lo = rasterize(make_points([(x_min, 0.0)]), np.zeros(1, dtype=np.float32), BOUNDS, RESOLUTION, layout=CACHE)
    ok = empty and not hi[0].any() and lo[0].sum() == 1
    return ok, ('3 far points dropped; bounds half-open [min, max)' if ok else
                f'far kept {bev[0].sum():.0f}, x_max kept {hi[0].sum():.0f}, '
                f'x_min kept {lo[0].sum():.0f}')


def check_normalize():
    """Scaling must not disturb the empty cells or the sign of anything."""
    points = make_points([(10.0, 0.0), (-20.0, 5.0)], rcs=30.0, vx=-4.0, vy=2.0)
    raw = rasterize(points, np.full(2, 0.25, dtype=np.float32), BOUNDS, RESOLUTION, layout=CACHE)
    out = normalize(raw, nsweeps=5)

    empty = raw[0] == 0
    zeros_kept = all(not out[k][empty].any() for k in range(5))
    signs = np.all(np.sign(out[np.array([1, 2, 3])]) == np.sign(raw[np.array([1, 2, 3])]))
    occ = raw[0] > 0
    monotone = bool(np.all(out[0][occ] > 0))
    finite = bool(np.isfinite(out).all())
    ok = zeros_kept and signs and monotone and finite
    return ok, ('empty cells stay 0 in every channel, signs and finiteness preserved' if ok else
                f'zeros_kept={zeros_kept} signs={signs} monotone={monotone} finite={finite}')


CHECKS = [
    ('convention', check_grid_convention),
    ('known', check_known_cells),
    ('aggregate', check_aggregation),
    ('bounds', check_out_of_bounds),
    ('normalize', check_normalize),
]


def run_all(prefix='  '):
    """Run every check, print a line each, return the list of failures."""
    failures = []
    for name, fn in CHECKS:
        try:
            ok, detail = fn()
        except Exception as exc:                       # an assert inside a helper
            ok, detail = False, f'{type(exc).__name__}: {exc}'
        print(f'{prefix}[{"PASS" if ok else "FAIL"}] {name:10} {detail}')
        if not ok:
            failures.append(name)
    return failures


def main():
    print(f'radar grid convention | {BEV["h"]}x{BEV["w"]} over '
          f'{BEV["h_meters"]}x{BEV["w_meters"]} m, {RESOLUTION} m/cell\n')
    failures = run_all()
    print()
    if failures:
        print(f'{len(failures)} check(s) FAILED: {", ".join(failures)}')
        sys.exit(1)
    print('all checks passed')


if __name__ == '__main__':
    main()
