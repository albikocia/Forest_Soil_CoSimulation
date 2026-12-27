"""SPHY 3.1 coupling: write PCRaster inputs + config, run the model, read daily soil water.

SPHY (Terink et al. 2015, FutureWater) is used unmodified from ``external/SPHY-master``.
We only (1) write its input maps/tables/forcing, (2) derive its config from the shipped
template ``sphy_config.cfg`` (changing only the keys listed below), (3) read its
reported root-zone and subzone water storage maps.
"""
from __future__ import annotations

import configparser
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .site import Grid

MV = -9999.0

# Variables SPHY reports for us (see SPHY's reporting.csv for all options):
# name, map output, average output, time series at stations, file name
REPORTING = [
    ("StorRootW", "D", "NONE", "D", "Rootw"),     # root-zone water storage [mm], daily maps
    ("StorSubW", "D", "NONE", "D", "Subw"),       # subzone water storage [mm], daily maps
    ("TotETactF", "NONE", "NONE", "D", "ETa"),    # actual evapotranspiration [mm/d]
    ("TotRootDF", "NONE", "NONE", "D", "Rootd"),  # lateral drainage out of the root zone [mm/d]
    ("TotRootRF", "NONE", "NONE", "D", "Rootr"),  # surface runoff [mm/d]
    ("Infil", "NONE", "NONE", "D", "Infil"),      # infiltration [mm/d]
    ("TotRootPF", "NONE", "NONE", "D", "Rootp"),  # percolation root zone -> subzone [mm/d]
]


def _pcr():
    import pcraster as pcr  # only available in the conda environment
    return pcr


def set_clone(grid: Grid) -> None:
    _pcr().setclone(grid.nrows, grid.ncols, grid.cell, grid.xmin, grid.ymax)


def write_map(path: Path, arr, kind: str = "scalar") -> None:
    pcr = _pcr()
    if kind == "scalar":
        m = pcr.numpy2pcr(pcr.Scalar, np.asarray(arr, np.float64), MV)
    elif kind == "nominal":
        m = pcr.numpy2pcr(pcr.Nominal, np.asarray(arr, np.int32), -9999)
    elif kind == "boolean":
        m = pcr.numpy2pcr(pcr.Boolean, np.asarray(arr, np.int32), -9999)
    else:
        raise ValueError(kind)
    pcr.report(m, str(path))


def write_forcing(folder: Path, name: str, values: np.ndarray, grid: Grid) -> None:
    """Spatially uniform daily forcing as a PCRaster map series name0000.001, name0000.002, ..."""
    from pcraster.framework import generateNameT
    folder.mkdir(parents=True, exist_ok=True)
    for t, v in enumerate(values, start=1):
        write_map(Path(generateNameT(str(folder / name), t)), np.full((grid.nrows, grid.ncols), float(v)))


def write_table(path: Path, mapping: dict) -> None:
    """PCRaster lookup table: '<landuse id> <value>' per line."""
    path.write_text("".join(f"{k} {v}\n" for k, v in mapping.items()))


def write_config(template: Path, out: Path, values: dict) -> None:
    cfg = configparser.RawConfigParser()
    cfg.optionxform = str                                    # keep SPHY's key spelling
    cfg.read(template)
    for (section, key), v in values.items():
        if not cfg.has_section(section):
            cfg.add_section(section)
        cfg.set(section, key, str(v))
    with open(out, "w") as f:
        cfg.write(f)


def prepare_run(run_dir: Path, sphy_dir: Path, grid: Grid, maps: dict, landuse_kc: dict,
                weather: pd.DataFrame, root_depth_mm, sub_depth_mm, latitude: float,
                station_xy: tuple) -> Path:
    """Write all inputs of one SPHY run into run_dir/input; returns the config path."""
    inp = run_dir / "input"
    out = run_dir / "output"
    (inp / "soil").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    set_clone(grid)
    write_map(inp / "clone.map", np.ones((grid.nrows, grid.ncols)), "boolean")
    write_map(inp / "dem.map", maps["dem"])
    write_map(inp / "slope.map", maps["slope"])
    write_map(inp / "latitude.map", np.full((grid.nrows, grid.ncols), latitude))
    write_map(inp / "landuse.map", maps["landuse"], "nominal")
    st = np.zeros((grid.nrows, grid.ncols), np.int32)
    r, c = grid.index(*station_xy)
    st[r, c] = 1
    write_map(inp / "stations.map", np.where(st > 0, st, -9999), "nominal")
    for layer in ("root", "sub"):
        for prop in ("sand", "clay", "OM", "bulk"):
            write_map(inp / "soil" / f"{layer}_{prop}.map", maps[f"{layer}_{prop}"])
    write_table(inp / "kc.tbl", landuse_kc)
    write_table(inp / "paved.tbl", {k: 0.0 for k in landuse_kc})
    with open(inp / "reporting.csv", "w") as f:
        f.write("name,map,avg,timeseries,filename,comment\n")
        for row in REPORTING:
            f.write(",".join(row) + ",\n")
    for col, name in (("prec_mm", "prec"), ("tavg_c", "tavg"), ("tmin_c", "tmin"), ("tmax_c", "tmax")):
        write_forcing(inp / "forcing", name, weather[col].to_numpy(), grid)

    d0, d1 = pd.Timestamp(weather.date.iloc[0]), pd.Timestamp(weather.date.iloc[-1])
    values = {
        ("MODULES", "GlacFLAG"): 0, ("MODULES", "SnowFLAG"): 1, ("MODULES", "RoutFLAG"): 0,
        ("MODULES", "LakeFLAG"): 0, ("MODULES", "ResFLAG"): 0, ("MODULES", "DynVegFLAG"): 0,
        ("MODULES", "GroundFLAG"): 1, ("MODULES", "SedFLAG"): 0, ("MODULES", "SedTransFLAG"): 0,
        ("DIRS", "inputdir"): inp.as_posix() + "/", ("DIRS", "outputdir"): out.as_posix() + "/",
        ("TIMING", "startyear_timestep1"): d0.year, ("TIMING", "startmonth_timestep1"): d0.month,
        ("TIMING", "startday_timestep1"): d0.day,
        ("TIMING", "startyear"): d0.year, ("TIMING", "startmonth"): d0.month, ("TIMING", "startday"): d0.day,
        ("TIMING", "endyear"): d1.year, ("TIMING", "endmonth"): d1.month, ("TIMING", "endday"): d1.day,
        ("TIMING", "spinupyears"): 0,
        ("GENERAL", "mask"): "clone.map", ("GENERAL", "dem"): "dem.map", ("GENERAL", "Slope"): "slope.map",
        ("GENERAL", "locations"): "stations.map",
        ("PEDOTRANSFER", "PedotransferFLAG"): 1,
        ("PEDOTRANSFER", "RootSandMap"): "soil/root_sand.map", ("PEDOTRANSFER", "RootClayMap"): "soil/root_clay.map",
        ("PEDOTRANSFER", "RootOMMap"): "soil/root_OM.map", ("PEDOTRANSFER", "RootBulkMap"): "soil/root_bulk.map",
        ("PEDOTRANSFER", "SubSandMap"): "soil/sub_sand.map", ("PEDOTRANSFER", "SubClayMap"): "soil/sub_clay.map",
        ("PEDOTRANSFER", "SubOMMap"): "soil/sub_OM.map", ("PEDOTRANSFER", "SubBulkMap"): "soil/sub_bulk.map",
        ("SOIL_INIT", "RootWater"): "", ("SOIL_INIT", "SubWater"): "",
        ("SOILPARS", "RootDepthFlat"): root_depth_mm, ("SOILPARS", "SubDepthFlat"): sub_depth_mm,
        ("INFILTRATION", "PavedFrac"): "paved.tbl",
        ("LANDUSE", "LandUse"): "landuse.map", ("LANDUSE", "KCstatic"): 1, ("LANDUSE", "CropFac"): "kc.tbl",
        ("PWS", "PWS_FLAG"): 0, ("OPENWATER", "ETOpenWaterFLAG"): 0,
        ("CLIMATE", "Prec"): "forcing/prec", ("CLIMATE", "Pcorr_fact"): 1, ("CLIMATE", "precNetcdfFLAG"): 0,
        ("CLIMATE", "Tair"): "forcing/tavg", ("CLIMATE", "Tcorr_fact"): 0, ("CLIMATE", "tempNetcdfFLAG"): 0,
        ("ETREF", "ETREF_FLAG"): 0, ("ETREF", "Lat"): "latitude.map",
        ("ETREF", "Tmin"): "forcing/tmin", ("ETREF", "TminNetcdfFLAG"): 0,
        ("ETREF", "Tmax"): "forcing/tmax", ("ETREF", "TmaxNetcdfFLAG"): 0,
        ("REPORTING", "RepTab"): "reporting.csv", ("REPORTING", "mm_rep_FLAG"): 0,
        ("REPORTING", "wbal_TSS_FLAG"): 0,
    }
    cfg_path = run_dir / "sphy_config.cfg"
    write_config(sphy_dir / "sphy_config.cfg", cfg_path, values)
    return cfg_path


def run(sphy_dir: Path, cfg_path: Path, log_path: Path) -> None:
    with open(log_path, "w") as log:
        p = subprocess.run([sys.executable, "sphy.py", str(cfg_path.resolve())], cwd=sphy_dir,
                           stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"SPHY failed (exit {p.returncode}), see {log_path}")


def read_storage(out_dir: Path, name: str, step: int) -> np.ndarray:
    """One daily map of a reported variable, e.g. read_storage(out, 'Rootw', 30) [mm]."""
    pcr = _pcr()
    from pcraster.framework import generateNameT
    return pcr.pcr2numpy(pcr.readmap(generateNameT(str(out_dir / name), step)), np.nan)
