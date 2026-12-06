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

    def test_engine_f0_surface_scales_f0_and_leaves_base_color(self):
        # ApplyIridescence: Reflectance = saturate(Reflectance * tint). Under Use F0 that is the F0 input.
        made = []

        class Socket:
            def __init__(self, value):
                self.default_value, self.links, self.is_linked = value, [], False

        class Sockets(list):
            # Indexed like a node's inputs: by position or by name.
            def __getitem__(self, key):
                return self[0] if isinstance(key, str) else list.__getitem__(self, key)

        class Node:
            def __init__(self, kind):
                self.kind, self.inputs = kind, Sockets(Socket(0.0) for _ in range(3))
                self.outputs = {"Facing": object(), 0: object()}
                self.operation = self.blend_type = None
                self.use_clamp = False
                made.append(self)

        class Inputs(dict):
            pass

        tree = SimpleNamespace(links=SimpleNamespace(new=lambda a, b: None))
        Node.id_data = tree
        nodes = SimpleNamespace(new=Node)
        image = SimpleNamespace(outputs=[object()], inputs={"Vector": Socket(None)}, id_data=tree, extension="REPEAT")
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: image)
        principled = SimpleNamespace(id_data=tree, inputs=Inputs({
            "Base Color": Socket((0.1, 0.1, 0.1, 1.0)), "Specular Tint": Socket((1.0, 1.0, 1.0, 1.0)),
            "Metallic": Socket(0.0), "F0": Socket((0.5, 0.5, 0.5, 1.0)), "Use F0": Socket(1.0)}))
        self.assertTrue(module.apply_layer_blend_iridescence(importer, nodes, record(), principled))
        multiply = [n for n in made if n.kind == "ShaderNodeMixRGB"]
        self.assertEqual(len(multiply), 1)
        self.assertEqual((multiply[0].blend_type, multiply[0].use_clamp), ("MULTIPLY", True))
        self.assertEqual(principled.inputs["Base Color"].default_value, (0.1, 0.1, 0.1, 1.0))


if __name__ == "__main__":
    unittest.main()
