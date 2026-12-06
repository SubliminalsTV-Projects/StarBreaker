"""Engine Illum colour terms (``Illum.cfxb`` ``GetMaterialAttribs``)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "sb_illum_utils", ADDON_ROOT / "starbreaker_addon" / "runtime" / "illum_utils.py"
)
illum_utils = importlib.util.module_from_spec(_SPEC)
sys.modules["sb_illum_utils"] = illum_utils
_SPEC.loader.exec_module(illum_utils)


class TermsTests(unittest.TestCase):
    def test_authored_colours_and_shininess(self) -> None:
        terms = illum_utils.primary_terms({"Diffuse": "0.58,0,0", "Specular": "0.9,0.8,0.7", "Shininess": "51"})
        self.assertEqual(terms.diffuse, (0.58, 0.0, 0.0))
        self.assertEqual(terms.specular, (0.9, 0.8, 0.7))
        self.assertAlmostEqual(terms.smoothness, 0.2)

    def test_omitted_attributes_take_the_exporter_defaults(self) -> None:
        terms = illum_utils.primary_terms({})
        self.assertEqual(terms.diffuse, (1.0, 1.0, 1.0))
        self.assertEqual(terms.specular, (0.04, 0.04, 0.04))
        self.assertAlmostEqual(terms.smoothness, 128 / 255)

    def test_blend_layer_reads_its_own_params(self) -> None:
        terms = illum_utils.blend_layer_terms(
            {"BlendLayer2DiffuseColor": "0.5,0.5,0.5", "BlendLayer2SpecularColor": "1,1,1", "BlendLayer2Glossiness": "255"})
        self.assertEqual((terms.diffuse, terms.specular, terms.smoothness), ((0.5,) * 3, (1.0,) * 3, 1.0))


class SmoothnessTests(unittest.TestCase):
    def test_shininess_scales_the_gloss_map(self) -> None:
        # Smoothness = MatSpecColor.w * smoothnessMap; roughness = 1 - smoothness.
        self.assertAlmostEqual(illum_utils.scaled_roughness(0.2, 0.5), 0.6)
        self.assertAlmostEqual(illum_utils.scaled_roughness(0.2, 1.0), 0.2)
        self.assertAlmostEqual(illum_utils.scaled_roughness(0.0, 0.0), 1.0)


class F0Tests(unittest.TestCase):
    def test_principled_reproduces_the_f0(self) -> None:
        for f0 in ((0.04, 0.04, 0.04), (0.9, 0.6, 0.3), (0.5, 0.5, 0.5), (0.0, 0.02, 0.01)):
            got = illum_utils.principled_f0(*illum_utils.f0_to_principled(f0))
            for g, w in zip(got, f0):
                self.assertAlmostEqual(g, w, places=6)

    def test_plain_dielectric_is_ior_one_and_a_half(self) -> None:
        ior, tint, level = illum_utils.f0_to_principled((0.04, 0.04, 0.04))
        self.assertAlmostEqual(ior, 1.5)
        self.assertEqual((tint, level), ((1.0, 1.0, 1.0), 0.5))

    def test_zero_f0_has_no_specular(self) -> None:
        self.assertEqual(illum_utils.f0_to_principled((0.0, 0.0, 0.0))[2], 0.0)

    def test_full_mirror_is_clamped(self) -> None:
        ior, _, _ = illum_utils.f0_to_principled((1.0, 1.0, 1.0))
        self.assertAlmostEqual(((ior - 1) / (ior + 1)) ** 2, illum_utils.F0_MAX)


if __name__ == "__main__":
    unittest.main()
