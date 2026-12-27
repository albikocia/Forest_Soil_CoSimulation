"""Above-ground simulation -> site rasters (terrain, slope, forest cover, robot tracks).

Everything is expressed in the Gazebo *world* frame of the Lehrforst simulation
(``ros_gz_lehrforst_sim``).  In that world the Lehrforst model is placed at x = 42 m
and rotated by 180 deg about the y axis, so a point (x, y, z) of the terrain mesh or
of ``tree_positions.csv`` appears in the world at (42 - x, y, -z).  The robot's
odometry is in the same frame (the robot spawns at the world origin).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator


@dataclass
class Grid:
    """Regular raster; row 0 is the northern (max y) edge, as in PCRaster."""
    xmin: float
    ymax: float
    cell: float
    nrows: int
    ncols: int

    @property
    def xc(self):  # cell-centre x of each column
        return self.xmin + (np.arange(self.ncols) + 0.5) * self.cell

    @property
    def yc(self):  # cell-centre y of each row
        return self.ymax - (np.arange(self.nrows) + 0.5) * self.cell

    def mesh(self):
        return np.meshgrid(self.xc, self.yc)

    def index(self, x, y):
        col = np.clip(((np.asarray(x) - self.xmin) / self.cell).astype(int), 0, self.ncols - 1)
        row = np.clip(((self.ymax - np.asarray(y)) / self.cell).astype(int), 0, self.nrows - 1)
        return row, col


def to_world(x, y, z, offset_x: float):
    """Lehrforst model coordinates -> Gazebo world coordinates."""
    return offset_x - np.asarray(x), np.asarray(y), -np.asarray(z)


def read_terrain_mesh(dae_path: str) -> np.ndarray:
    """Vertices (N, 3) of the COLLADA ground mesh used by Gazebo."""
    root = ET.parse(dae_path).getroot()
    ns = root.tag.split("}")[0] + "}"
    for arr in root.iter(ns + "float_array"):
        if "position" in arr.get("id", "").lower():
            v = np.array(arr.text.split(), float).reshape(-1, 3)
            return np.unique(np.round(v, 3), axis=0)
    raise ValueError(f"no vertex positions found in {dae_path}")


def make_grid(xw, yw, cell: float, extent=None) -> Grid:
    if extent is None:
        extent = (xw.min(), xw.max(), yw.min(), yw.max())
    x0, x1, y0, y1 = extent
    ncols = int(np.floor((x1 - x0) / cell))
    nrows = int(np.floor((y1 - y0) / cell))
    return Grid(xmin=x0, ymax=y1, cell=cell, nrows=nrows, ncols=ncols)


def dem_from_mesh(vertices_world: np.ndarray, grid: Grid) -> np.ndarray:
    """Linear interpolation of the terrain mesh at the cell centres (nearest outside the hull)."""
    xy, z = vertices_world[:, :2], vertices_world[:, 2]
    X, Y = grid.mesh()
    dem = LinearNDInterpolator(xy, z)(X, Y)
    gaps = np.isnan(dem)
    if gaps.any():
        dem[gaps] = NearestNDInterpolator(xy, z)(X[gaps], Y[gaps])
    return dem


def slope(dem: np.ndarray, cell: float) -> np.ndarray:
    """Slope as gradient magnitude (m/m), the unit SPHY expects."""
    gy, gx = np.gradient(dem, cell)
    return np.hypot(gx, gy)


def load_trees(csv_path: str, offset_x: float) -> pd.DataFrame:
    """Tree inventory (x, y, z, bhd [cm]) -> world coordinates, dbh in metres."""
    t = pd.read_csv(csv_path)
    xw, yw, zw = to_world(t["x"], t["y"], t["z"], offset_x)
    return pd.DataFrame({"x": xw, "y": yw, "z": zw, "dbh_m": t["bhd"] / 100.0})


def canopy_cover(trees: pd.DataFrame, grid: Grid, crown_a: float, crown_b: float, subsample: int = 4) -> np.ndarray:
    """Fraction of each cell covered by tree crowns.

    Crown radius r = crown_a + crown_b * dbh (a linear crown-width allometry); crowns are
    discs, evaluated on a sub-grid of ``subsample`` x ``subsample`` points per cell.
    """
    s = subsample
    fx = grid.xmin + (np.arange(grid.ncols * s) + 0.5) * grid.cell / s
    fy = grid.ymax - (np.arange(grid.nrows * s) + 0.5) * grid.cell / s
    FX, FY = np.meshgrid(fx, fy)
    covered = np.zeros(FX.shape, bool)
    radius = crown_a + crown_b * trees["dbh_m"].to_numpy()
    for x, y, r in zip(trees["x"].to_numpy(), trees["y"].to_numpy(), radius):
        if x < fx[0] - r or x > fx[-1] + r or y < fy[-1] - r or y > fy[0] + r:
            continue
        covered |= (FX - x) ** 2 + (FY - y) ** 2 <= r * r
    return covered.reshape(grid.nrows, s, grid.ncols, s).mean(axis=(1, 3))


def landuse_classes(cover: np.ndarray, closed: float, open_: float) -> np.ndarray:
    """1 = closed canopy, 2 = open canopy, 3 = gap (SPHY land-use ids)."""
    lu = np.full(cover.shape, 3, dtype=np.int32)
    lu[cover >= open_] = 2
    lu[cover >= closed] = 1
    return lu


def track_fraction(path_xy: np.ndarray, grid: Grid, track_width: float, wheel_width: float,
                   subsample: int = 8) -> np.ndarray:
    """Fraction of each cell's area run over by the robot's wheels along ``path_xy``.

    Two wheel tracks at +-track_width/2 from the robot centre line, each ``wheel_width`` wide.
    """
    s = subsample
    fx = grid.xmin + (np.arange(grid.ncols * s) + 0.5) * grid.cell / s
    fy = grid.ymax - (np.arange(grid.nrows * s) + 0.5) * grid.cell / s
    FX, FY = np.meshgrid(fx, fy)
    hit = np.zeros(FX.shape, bool)
    p = np.asarray(path_xy, float)
    for a, b in zip(p[:-1], p[1:]):
        d = b - a
        L = np.hypot(*d)
        if L == 0:
            continue
        u = d / L
        n = np.array([-u[1], u[0]])
        t = (FX - a[0]) * u[0] + (FY - a[1]) * u[1]          # along-track coordinate
        o = (FX - a[0]) * n[0] + (FY - a[1]) * n[1]          # across-track offset
        on_seg = (t >= 0) & (t <= L)
        in_wheel = np.abs(np.abs(o) - track_width / 2) <= wheel_width / 2
        hit |= on_seg & in_wheel
    return hit.reshape(grid.nrows, s, grid.ncols, s).mean(axis=(1, 3))
