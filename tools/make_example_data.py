"""Create the *synthetic placeholder* inputs in data/ (soil pits, weather, robot route, GPR line).

These stand in for real measurements until site data are available; replace the CSV files
with measured data in the same format (see docs/DESIGN.md, "From measurements to model").
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)

# --- soil pits: Cambisol-type profile (Ah / Bv / C), values vary between pits ------------------
pits = [(-20, 15), (-15, -15), (5, 6), (22, -10), (32, 16)]
rows = []
for i, (x, y) in enumerate(pits, start=1):
    ah = rng.uniform(6, 11)
    bv = rng.uniform(45, 65)
    measured = i in (1, 3, 4)                     # bulk density only measured in three pits
    for name, top, bot, sand, clay, om, bd in [
        ("Ah", 0, ah, 32, 17, 5.5, 1.00),
        ("Bv", ah, bv, 36, 22, 1.5, 1.38),
        ("C", bv, 150, 52, 14, 0.4, 1.58),
    ]:
        rows.append(dict(pit=f"P{i}", x=x, y=y, horizon=name, top_cm=round(top, 1), bottom_cm=round(bot, 1),
                         sand_pct=round(sand + rng.normal(0, 4), 1), clay_pct=round(clay + rng.normal(0, 3), 1),
                         om_pct=round(max(0.2, om * rng.uniform(0.8, 1.2)), 2),
                         bulk_density_gcm3=round(bd + rng.normal(0, 0.05), 2) if measured else np.nan))
with open("data/soil_samples.csv", "w") as f:
    f.write("# SYNTHETIC placeholder soil pits (world coordinates, m). Replace with measured data.\n")
    pd.DataFrame(rows).to_csv(f, index=False)

# --- daily weather, 1 Sep - 30 Nov 2026 -----------------------------------------------------------
days = pd.date_range("2026-09-01", "2026-11-30", freq="D")
doy = days.dayofyear.to_numpy()
tavg = 9.0 - 10.0 * np.cos(2 * np.pi * (doy - 20) / 365) + rng.normal(0, 2.0, len(days))
trange = rng.uniform(5, 11, len(days))
wet = np.zeros(len(days), bool)
for k in range(1, len(days)):                     # two-state Markov chain for wet days
    wet[k] = rng.random() < (0.55 if wet[k - 1] else 0.25)
prec = np.where(wet, rng.gamma(0.8, 7.0, len(days)), 0.0)
with open("data/weather_daily.csv", "w") as f:
    f.write("# SYNTHETIC placeholder daily weather. Replace with station data (e.g. GeoSphere Austria).\n")
    pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "prec_mm": prec.round(1), "tavg_c": tavg.round(1),
                  "tmin_c": (tavg - trange / 2).round(1), "tmax_c": (tavg + trange / 2).round(1)}).to_csv(f, index=False)

# --- robot route (driven repeatedly) and GPR survey line, Gazebo world frame ------------------------
pd.DataFrame({"x": [-8.0, 6.0, 22.0], "y": [-1.0, 1.0, 4.0]}).to_csv("data/robot_route.csv", index=False)
pd.DataFrame({"x": [9.0, 11.0], "y": [8.0, -6.0]}).to_csv("data/gpr_line.csv", index=False)
print("written: data/soil_samples.csv, data/weather_daily.csv, data/robot_route.csv, data/gpr_line.csv")
