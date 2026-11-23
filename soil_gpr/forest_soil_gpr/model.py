"""Educational two-layer bucket hydrology and dielectric quick-look model.

All inputs are synthetic scenario parameters, not measurements of a forest.
The preview radar calculation is NOT a replacement for gprMax FDTD results.
"""

from dataclasses import dataclass, replace
from math import exp, pi, sqrt


C0 = 299_792_458.0


@dataclass(frozen=True)
class Layer:
    name: str
    depth_m: float
    sand: float
    clay: float
    bulk_density_g_cm3: float
    particle_density_g_cm3: float
    moisture: float
    field_capacity: float
    wilting_point: float
    saturated_conductivity_mm_day: float

    @property
    def porosity(self) -> float:
        return 1.0 - self.bulk_density_g_cm3 / self.particle_density_g_cm3

    @property
    def silt(self) -> float:
        return 1.0 - self.sand - self.clay

    def validate(self) -> None:
        assert self.depth_m > 0, f"{self.name}: depth must be positive"
        assert 0 <= self.sand <= 1 and 0 <= self.clay <= 1
        assert self.sand + self.clay <= 1
        assert 0 < self.bulk_density_g_cm3 < self.particle_density_g_cm3
        assert 0 <= self.wilting_point < self.field_capacity < self.porosity
        assert 0 <= self.moisture <= self.porosity
        assert self.saturated_conductivity_mm_day >= 0


@dataclass(frozen=True)
class Weather:
    day: int
    rain_mm: float
    potential_et_mm: float


def water_mm(layer: Layer) -> float:
    return layer.moisture * layer.depth_m * 1000.0


def dielectric_crim(layer: Layer) -> float:
    """CRIM approximation at radar frequency: air=1, water=80, solid=4.7.

    Illustrative, non-dispersive proxy. For EM simulation the generated gprMax
    files use its documented Peplinski dispersive soil model instead.
    """
    solid = 1.0 - layer.porosity
    air = layer.porosity - layer.moisture
    return (solid * sqrt(4.7) + air + layer.moisture * sqrt(80.0)) ** 2


def hydrology_step(layers: list[Layer], weather: Weather) -> tuple[list[Layer], dict]:
    """Conservative daily cascade bucket, mm of water per m².

    Assumptions: infiltration is capped by top-layer saturated conductivity;
    excess rain is surface runoff; ET is top-first and cannot draw below wilt;
    excess above field capacity drains to the next layer (or deep drainage).
    No lateral subsurface flow, root uptake model, freezing, or calibration.
    """
    if weather.rain_mm < 0 or weather.potential_et_mm < 0:
        raise ValueError("Rain and potential ET must be nonnegative")
    if not layers:
        raise ValueError("At least one layer required")
    for layer in layers:
        layer.validate()

    rain = weather.rain_mm
    infiltration = min(rain, layers[0].saturated_conductivity_mm_day)
    runoff = rain - infiltration
    remaining_et = weather.potential_et_mm
    carried = infiltration
    updated = []
    et_actual = 0.0
    for layer in layers:
        capacity = layer.porosity * layer.depth_m * 1000.0
        storage = water_mm(layer) + carried
        overflow = max(0.0, storage - capacity)
        storage = min(storage, capacity)
        drainage = min(
            max(0.0, storage - layer.field_capacity * layer.depth_m * 1000.0),
            layer.saturated_conductivity_mm_day,
        )
        storage -= drainage
        available_et = max(0.0, storage - layer.wilting_point * layer.depth_m * 1000.0)
        et = min(remaining_et, available_et)
        storage -= et
        remaining_et -= et
        et_actual += et
        updated.append(replace(layer, moisture=storage / (layer.depth_m * 1000.0)))
        carried = overflow + drainage

    deep_drainage = carried
    initial = sum(map(water_mm, layers))
    final = sum(map(water_mm, updated))
    error = initial + rain - final - et_actual - deep_drainage - runoff
    if abs(error) > 1e-7:
        raise ArithmeticError(f"Water mass balance error: {error} mm")
    return updated, {
        "runoff_mm": runoff,
        "infiltration_mm": infiltration,
        "actual_et_mm": et_actual,
        "deep_drainage_mm": deep_drainage,
        "storage_mm": final,
        "mass_balance_error_mm": error,
    }


def ricker(t_s: float, centre_s: float, frequency_hz: float) -> float:
    a = pi * frequency_hz * (t_s - centre_s)
    return (1 - 2 * a * a) * exp(-a * a)


def preview_trace(layers: list[Layer], samples: int = 500, duration_ns: float = 10.0):
    """Idealized layered-interface A-scan, NOT an FDTD simulation.

    Uses normal-incidence Fresnel coefficients, approximate transmission and
    a user-defined absorption factor, no scattering or antenna response.
    """
    eps = [1.0] + [dielectric_crim(x) for x in layers]
    times = [i * duration_ns / (samples - 1) for i in range(samples)]
    # An air/soil reflection and each deeper material boundary.
    arrivals = []
    accumulated_s = 0.0
    transmitted = 1.0
    for i in range(len(eps) - 1):
        n1, n2 = sqrt(eps[i]), sqrt(eps[i + 1])
        reflection = (n1 - n2) / (n1 + n2)
        arrivals.append((accumulated_s * 1e9 + 2.0, transmitted * reflection))
        transmitted *= max(0.0, 1 - reflection * reflection) * 0.7
        accumulated_s += 2 * layers[i].depth_m * n2 / C0
    values = [
        sum(amplitude * ricker(t * 1e-9, centre * 1e-9, 0.9e9)
            for centre, amplitude in arrivals)
        for t in times
    ]
    return times, values
