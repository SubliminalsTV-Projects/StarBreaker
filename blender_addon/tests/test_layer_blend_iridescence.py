import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "starbreaker_addon/runtime/importer/layer_blend_iridescence.py"
spec = importlib.util.spec_from_file_location("layer_blend_iridescence", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def record(shader="LayerBlend_V2", flag=True, slots=None, params=None):
    return SimpleNamespace(shader_family=shader, decoded_feature_flags=SimpleNamespace(has_iridescence=flag),
        texture_slots=slots if slots is not None else [SimpleNamespace(role="iridescence", export_path="gradient.png")],
        public_params=params if params is not None else {"IridescenceStrength": 1, "IridescenceThicknessU": 1,
                                                         "IridescenceThicknessV": 0.30000001})


class LayerBlendIridescenceTests(unittest.TestCase):
    def test_iridescent_layer_blend_reads_gradient_and_params(self):
        self.assertEqual(module.iridescence_inputs(record()), ("gradient.png", 1.0, 1.0, 0.30000001))

    def test_missing_params_use_shader_defaults(self):
        self.assertEqual(module.iridescence_inputs(record(params={})), ("gradient.png", 1.0, 1.0, 1.0))

    def test_no_iridescence_without_flag_gradient_or_layer_blend(self):
        self.assertIsNone(module.iridescence_inputs(record(flag=False)))
        self.assertIsNone(module.iridescence_inputs(record(slots=[SimpleNamespace(role="iridescence", export_path=None)])))
        self.assertIsNone(module.iridescence_inputs(record(slots=[SimpleNamespace(role="blend_mask", export_path="m")])))
        self.assertIsNone(module.iridescence_inputs(record(shader="HardSurface")))   # HardSurface has its own path

    def test_tint_matches_apply_iridescence(self):
        # iridescence.cfib: tint = (gradient - 0.25) * strength * 3 + 1
        for strength in (1.0, 0.5, 0.0):
            scale, offset = module.iridescence_tint_coefficients(strength)
            for g in (0.0, 0.25, 0.58, 1.0):
                self.assertAlmostEqual(g * scale + offset, (g - 0.25) * strength * 3 + 1)


if __name__ == "__main__":
    unittest.main()
