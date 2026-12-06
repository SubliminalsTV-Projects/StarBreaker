"""Engine HAL hue / luminance shift (``Layer_ApplyComplementWearAndHAL``)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "sb_hal_utils", ADDON_ROOT / "starbreaker_addon" / "runtime" / "hal_utils.py"
)
hal_utils = importlib.util.module_from_spec(_SPEC)
sys.modules["sb_hal_utils"] = hal_utils
_SPEC.loader.exec_module(hal_utils)


def _lut(fn):
    return [[[fn(x, y, z) for x in range(8)] for y in range(8)] for z in range(16)]


# The identity LUT: each texel holds its own coordinate, as the game's greys do.
IDENTITY = _lut(lambda x, y, z: (x / 7, y / 7, (z % 8) / 7))


class HalShiftTests(unittest.TestCase):
    def test_channels_map_to_signed_hue_and_doubled_luminance(self) -> None:
        self.assertEqual(hal_utils.hal_shifts(0.5, 0.5), (0.0, 1.0))
        hue, lum = hal_utils.hal_shifts(0.73, 0.26)
        self.assertAlmostEqual(hue, 0.46)
        self.assertAlmostEqual(lum, 0.52)

    def test_neutral_luminance_leaves_colour(self) -> None:
        self.assertEqual(hal_utils.luminance_scaled((0.2, 0.4, 0.6), 1.0), (0.2, 0.4, 0.6))

    def test_luminance_range_is_twenty_percent(self) -> None:
        # ADP Black's HAL.b 0.26: factor = 0.52 * 0.2 + 0.8 = 0.904.
        out = hal_utils.luminance_scaled((0.5, 0.5, 0.5), 0.52)
        for channel in out:
            self.assertAlmostEqual(channel, 0.452)
        self.assertEqual(hal_utils.luminance_scaled((0.9, 0.9, 0.9), 2.0), (1.0, 1.0, 1.0))


class LutLookupTests(unittest.TestCase):
    def test_texel_centres_land_on_texels(self) -> None:
        self.assertEqual(hal_utils.lut_texel((0.0, 1.0, 1.0), 0.3), (0.0, 7.0, 7.0))
        self.assertEqual(hal_utils.lut_texel((0.0, 0.0, 0.0), -0.3), (0.0, 0.0, 8.0))

    def test_identity_lut_returns_the_colour(self) -> None:
        for color in ((0.1, 0.5, 0.9), (1.0, 0.0, 0.3)):
            for hue in (0.5, -0.5):
                for got, want in zip(hal_utils.sample_lut(IDENTITY, color, hue), color):
                    self.assertAlmostEqual(got, want)

    def test_negative_shift_reads_the_second_half(self) -> None:
        lut = _lut(lambda x, y, z: (1.0, 0.0, 0.0) if z >= 8 else (0.0, 1.0, 0.0))
        self.assertEqual(hal_utils.sample_lut(lut, (0.4, 0.4, 1.0), -0.1), (1.0, 0.0, 0.0))
        self.assertEqual(hal_utils.sample_lut(lut, (0.4, 0.4, 1.0), 0.1), (0.0, 1.0, 0.0))

    def test_lookup_is_trilinear(self) -> None:
        lut = _lut(lambda x, y, z: (x + 10 * y + 100 * z, 0.0, 0.0))
        got = hal_utils.sample_lut(lut, (0.5, 0.25, 0.5), 0.2)[0]
        self.assertAlmostEqual(got, 3.5 + 17.5 + 350.0)


class ApplyHalTests(unittest.TestCase):
    def test_no_shift_is_identity(self) -> None:
        lut = _lut(lambda x, y, z: (0.0, 0.0, 0.0))
        self.assertEqual(hal_utils.apply_hal(lut, (0.3, 0.6, 0.9), 0.0, 1.0), (0.3, 0.6, 0.9))

    def test_blends_toward_lut_by_absolute_shift(self) -> None:
        lut = _lut(lambda x, y, z: (1.0, 1.0, 1.0))
        for hue in (0.25, -0.25):
            out = hal_utils.apply_hal(lut, (0.2, 0.2, 0.2), hue, 1.0)
            for channel in out:
                self.assertAlmostEqual(channel, 0.2 + 0.8 * 0.25)

    def test_greys_only_take_the_luminance_through_an_identity_lut(self) -> None:
        out = hal_utils.apply_hal(IDENTITY, (0.25, 0.25, 0.25), 0.46, 0.52)
        for channel in out:
            self.assertAlmostEqual(channel, 0.25 * 0.904)


class StripUvTests(unittest.TestCase):
    def test_strip_addresses_texel_centres_bottom_up(self) -> None:
        u, v = hal_utils.strip_uv(0.0, 0.0, 0)
        self.assertAlmostEqual(u, 0.5 / 8)
        self.assertAlmostEqual(v, 1.0 - 0.5 / 128)
        u, v = hal_utils.strip_uv(7.0, 7.0, 15)
        self.assertAlmostEqual(u, 7.5 / 8)
        self.assertAlmostEqual(v, 0.5 / 128)


if __name__ == "__main__":
    unittest.main()
