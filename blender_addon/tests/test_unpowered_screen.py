import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "starbreaker_addon/runtime/importer/unpowered_screen.py"
spec = importlib.util.spec_from_file_location("unpowered_screen", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Nodes(list):
    def new(self, kind):
        inputs = {name: SimpleNamespace(default_value=None) for name in ("Base Color", "Roughness")}
        node = SimpleNamespace(kind=kind, inputs=inputs, outputs=[SimpleNamespace(name="BSDF")], location=None, label="")
        self.append(node)
        return node


class UnpoweredScreenTests(unittest.TestCase):
    def test_a_screen_with_nothing_to_show_is_dark_glass(self):
        nodes = Nodes()
        surface = module.build_unpowered_screen(nodes, (1.0, 2.0))
        (glass,) = nodes
        self.assertEqual(glass.kind, "ShaderNodeBsdfPrincipled")
        self.assertIs(surface, glass.outputs[0])
        self.assertEqual(glass.location, (1.0, 2.0))
        self.assertLess(max(glass.inputs["Base Color"].default_value[:3]), 0.01, "no picture, no glow")
        self.assertLess(glass.inputs["Roughness"].default_value, 0.2, "glossy cover glass")


if __name__ == "__main__":
    unittest.main()
