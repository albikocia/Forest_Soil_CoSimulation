import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from forest_soil_gpr.model import Layer, Weather, dielectric_crim, hydrology_step, preview_trace, water_mm
from forest_soil_gpr.gprmax_io import generate_gprmax_input


def layer(name, moisture=0.15):
    return Layer(name, 0.20, 0.5, 0.2, 1.35, 2.65, moisture, 0.30, 0.10, 40.0)


class SoilTests(unittest.TestCase):
    def test_mass_conservation(self):
        layers = [layer("top"), layer("bottom", .20)]
        before = sum(map(water_mm, layers))
        after, flux = hydrology_step(layers, Weather(1, 60, 2.0))
        self.assertAlmostEqual(
            before + 60,
            sum(map(water_mm, after)) + flux["actual_et_mm"]
            + flux["runoff_mm"] + flux["deep_drainage_mm"],
            places=7,
        )

    def test_dielectric_rises_with_water(self):
        self.assertGreater(dielectric_crim(layer("wet", .35)), dielectric_crim(layer("dry", .12)))

    def test_no_negative_storage(self):
        after, _ = hydrology_step([layer("top", .101)], Weather(1, 0, 100))
        self.assertGreaterEqual(after[0].moisture, after[0].wilting_point)

    def test_preview_length(self):
        t, values = preview_trace([layer("a"), layer("b", .25)], samples=100)
        self.assertEqual(len(t), 100)
        self.assertEqual(len(values), 100)

    def test_generated_gprmax_model_contains_two_moisture_dependent_soils(self):
        with TemporaryDirectory() as folder:
            path = generate_gprmax_input(
                [layer("top", .12), layer("bottom", .30)], Path(folder) / "day.in", 1
            )
            data = path.read_text()
            self.assertIn("#soil_peplinski: 0.5000 0.2000", data)
            self.assertIn("0.1150 0.1250 upper_soil", data)
            self.assertIn("0.2950 0.3050 lower_soil", data)
            self.assertIn("#hertzian_dipole", data)
            self.assertIn("#rx:", data)


if __name__ == "__main__":
    unittest.main()
