"""Soil description from field measurements -> SPHY soil maps and GPR soil profiles.

Input is a table of soil-pit horizons (``data/soil_samples.csv``)::

    pit, x, y, horizon, top_cm, bottom_cm, sand_pct, clay_pct, om_pct, bulk_density_gcm3

(world coordinates; bulk density may be left empty when it was not measured).

* SPHY works with two soil layers (root zone, subzone).  Their sand / clay / organic
  matter maps are the thickness-weighted horizon averages of each pit, interpolated
  between pits by inverse-distance weighting (IDW).
* SPHY turns texture into hydraulic properties with the Saxton & Rawls (2006)
  pedotransfer functions and a *bulk-density factor* (measured / "normal" density).
  We compute that factor from measured densities, and raise it in wheel tracks to
  represent compaction by the robot.
* For GPR the horizons themselves are needed, so the same pits are interpolated per
  horizon at the positions along the robot path.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------
# Saxton & Rawls (2006) - same equations as SPHY's utilities/pedotransfer.py
# S, C as fractions, OM in %, DF = bulk-density factor
# ---------------------------------------------------------------------------------

def sr_wilting(S, C, OM):
    t = -0.024 * S + 0.487 * C + 0.006 * OM + 0.005 * S * OM - 0.013 * C * OM + 0.068 * S * C + 0.031
    return t + (0.14 * t - 0.02)


def sr_field(S, C, OM):
    t = -0.251 * S + 0.195 * C + 0.011 * OM + 0.006 * S * OM - 0.027 * C * OM + 0.452 * S * C + 0.299
    return t + (1.283 * t ** 2 - 0.374 * t - 0.015)


def sr_sat(S, C, OM):
    t = 0.278 * S + 0.034 * C + 0.022 * OM - 0.018 * S * OM - 0.027 * C * OM - 0.584 * S * C + 0.078
    poros = t + (0.636 * t - 0.107)
    return poros + sr_field(S, C, OM) - 0.097 * S + 0.043


def sr_normal_density(S, C, OM):
    """Bulk density [g/cm3] the PTF assumes for this texture ("normal density")."""
    return (1.0 - sr_sat(S, C, OM)) * 2.65


def sr_adjusted(S, C, OM, DF):
    """Field capacity and saturation adjusted for the density factor DF (Eqs. 6-10)."""
    sat_adj = 1.0 - sr_normal_density(S, C, OM) * DF / 2.65
    fc_adj = sr_field(S, C, OM) + 0.2 * (sr_sat(S, C, OM) - sat_adj)
    return fc_adj, sat_adj


# ---------------------------------------------------------------------------------

def load_samples(path: str) -> pd.DataFrame:
    s = pd.read_csv(path, comment="#")
    S, C, OM = s.sand_pct / 100, s.clay_pct / 100, s.om_pct
    normal = sr_normal_density(S, C, OM)
    measured = s["bulk_density_gcm3"] if "bulk_density_gcm3" in s else np.nan
    s["density_factor"] = measured / normal      # NaN where bulk density was not measured
    return s


def layer_average(samples: pd.DataFrame, top_mm: float, bottom_mm: float) -> pd.DataFrame:
    """Thickness-weighted sand/clay/OM/density factor of every pit for one depth layer."""
    rows = []
    for pit, h in samples.groupby("pit"):
        h = h.sort_values("top_cm")
        top = h.top_cm.to_numpy() * 10.0
        bot = h.bottom_cm.to_numpy() * 10.0
        bot[-1] = max(bot[-1], bottom_mm)                     # deepest horizon continues down
        w = np.clip(np.minimum(bot, bottom_mm) - np.maximum(top, top_mm), 0, None)
        if w.sum() == 0:
            continue
        avg = lambda col: float(np.sum(w * h[col].to_numpy()) / w.sum())  # noqa: E731
        rows.append(dict(pit=pit, x=h.x.iloc[0], y=h.y.iloc[0], sand_pct=avg("sand_pct"),
                         clay_pct=avg("clay_pct"), om_pct=avg("om_pct"), density_factor=avg("density_factor")))
    return pd.DataFrame(rows)


def idw(xs, ys, values, xq, yq, power: float = 2.0, default: float = np.nan):
    """Inverse-distance weighting of point values to query points (any shape).

    Points with NaN values (not measured) are ignored; ``default`` if none is left.
    """
    xs, ys, values = (np.asarray(a, float) for a in (xs, ys, values))
    ok = ~np.isnan(values)
    if not ok.any():
        return np.full(np.broadcast(np.asarray(xq), np.asarray(yq)).shape, default)
    xs, ys, values = xs[ok], ys[ok], values[ok]
    xq, yq = np.asarray(xq, float), np.asarray(yq, float)
    d = np.hypot(xq[..., None] - np.asarray(xs), yq[..., None] - np.asarray(ys))
    w = 1.0 / np.maximum(d, 1e-6) ** power
    return np.sum(w * np.asarray(values), axis=-1) / np.sum(w, axis=-1)


def compaction_increase(passes: int, per_pass: float, maximum: float) -> float:
    """Relative bulk-density increase of a wheel track after ``passes`` passes."""
    return min(per_pass * passes, maximum)


def in_wheel_track(x, y, path_xy, track_width: float, wheel_width: float) -> np.ndarray:
    """True where a point lies inside one of the two wheel tracks along ``path_xy``."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    hit = np.zeros(np.broadcast(x, y).shape, bool)
    p = np.asarray(path_xy, float)
    for a, b in zip(p[:-1], p[1:]):
        d = b - a
        L = np.hypot(*d)
        if L == 0:
            continue
        u = d / L
        t = (x - a[0]) * u[0] + (y - a[1]) * u[1]
        o = -(x - a[0]) * u[1] + (y - a[1]) * u[0]
        hit |= (t >= 0) & (t <= L) & (np.abs(np.abs(o) - track_width / 2) <= wheel_width / 2)
    return hit


def horizons_at(samples: pd.DataFrame, x: float, y: float, power: float = 2.0) -> pd.DataFrame:
    """Horizon sequence at (x, y): depths and properties interpolated from the pits.

    All pits must use the same horizon names in the same order (as in a soil survey).
    """
    order = samples.groupby("horizon").top_cm.mean().sort_values().index.tolist()
    rows = []
    for name in order:
        h = samples[samples.horizon == name]
        val = lambda col: float(idw(h.x, h.y, h[col], x, y, power, default=1.0))  # noqa: E731
        rows.append(dict(horizon=name, top_cm=val("top_cm"), bottom_cm=val("bottom_cm"),
                         sand_pct=val("sand_pct"), clay_pct=val("clay_pct"), om_pct=val("om_pct"),
                         density_factor=val("density_factor")))
    prof = pd.DataFrame(rows)
    prof["top_cm"] = np.r_[0.0, prof.bottom_cm.to_numpy()[:-1]]  # make the sequence contiguous
    return prof


def hydraulic_points(prof: pd.DataFrame):
    """Wilting point, field capacity and saturation of each horizon (Saxton & Rawls 2006,
    density-adjusted in the same way as SPHY's pedotransfer)."""
    S, C, OM = prof.sand_pct.to_numpy() / 100, prof.clay_pct.to_numpy() / 100, prof.om_pct.to_numpy()
    wp = sr_wilting(S, C, OM)
    fc, sat = sr_adjusted(S, C, OM, prof.density_factor.to_numpy())
    return np.asarray(wp, float), np.asarray(fc, float), np.asarray(sat, float)


def theta_at_wetness(wp, fc, sat, r: float):
    """Water content at relative wetness r: 0 = wilting point, 1 = field capacity, 2 = saturation.

    Wilting point (-1500 kPa) and field capacity (-33 kPa) are defined at the same matric
    potential for every soil, so soils at equal r are close to hydraulic equilibrium
    (piecewise-linear stand-in for a full retention curve)."""
    return np.where(r <= 1.0, wp + r * (fc - wp), fc + (r - 1.0) * (sat - fc))


def layer_thickness(prof: pd.DataFrame, top_mm: float, bottom_mm: float) -> np.ndarray:
    """Thickness [mm] of each horizon inside [top_mm, bottom_mm]; the deepest horizon is extended."""
    top = prof.top_cm.to_numpy() * 10.0
    bot = prof.bottom_cm.to_numpy() * 10.0
    bot[-1] = max(bot[-1], bottom_mm)
    return np.clip(np.minimum(bot, bottom_mm) - np.maximum(top, top_mm), 0.0, None)


def layer_wetness(prof: pd.DataFrame, top_mm: float, bottom_mm: float, water_mm: float) -> float:
    """Relative wetness r shared by all horizons of one SPHY layer, chosen so that the layer's
    water is conserved: sum_h theta_h(r) * d_h = water_mm (piecewise linear in r)."""
    wp, fc, sat = hydraulic_points(prof)
    d = layer_thickness(prof, top_mm, bottom_mm)
    w0, w1, w2 = (float(np.sum(v * d)) for v in (wp, fc, sat))
    if water_mm <= w1:
        return float(np.clip((water_mm - w0) / (w1 - w0), 0.0, 1.0))
    return float(np.clip(1.0 + (water_mm - w1) / (w2 - w1), 1.0, 2.0))


def soil_slabs(prof: pd.DataFrame, root_mm: float, r_root: float, r_sub: float,
               max_depth_mm: float) -> pd.DataFrame:
    """Horizons split at the root-zone / subzone boundary, each with its water content at the
    relative wetness of its SPHY layer (r_root above root_mm, r_sub below, down to max_depth_mm).
    Returns rows: top_mm, bottom_mm, horizon, sand_pct, clay_pct, om_pct, density_factor,
    bulk_density_gcm3, theta.
    """
    wp, fc, sat = hydraulic_points(prof)
    th_root = theta_at_wetness(wp, fc, sat, r_root)
    th_sub = theta_at_wetness(wp, fc, sat, r_sub)
    rows = []
    top = prof.top_cm.to_numpy() * 10
    bot = prof.bottom_cm.to_numpy() * 10
    bot[-1] = max(bot[-1], max_depth_mm)
    for i, h in prof.reset_index(drop=True).iterrows():
        cuts = sorted({top[i], bot[i], *[c for c in (root_mm,) if top[i] < c < bot[i]]})
        for a, b in zip(cuts[:-1], cuts[1:]):
            a, b = min(a, max_depth_mm), min(b, max_depth_mm)
            if b <= a:
                continue
            theta = th_root[i] if b <= root_mm else th_sub[i]
            S, C, OM = h.sand_pct / 100, h.clay_pct / 100, h.om_pct
            rows.append(dict(top_mm=a, bottom_mm=b, horizon=h.horizon, sand_pct=h.sand_pct,
                             clay_pct=h.clay_pct, om_pct=h.om_pct, density_factor=h.density_factor,
                             bulk_density_gcm3=float(sr_normal_density(S, C, OM) * h.density_factor),
                             theta=float(theta)))
    return pd.DataFrame(rows)
