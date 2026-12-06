import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "starbreaker_addon/runtime/importer/layer_blend_ao.py"
spec = importlib.util.spec_from_file_location("layer_blend_ao", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Socket:
    def __init__(self, node=None, index=0, value=0.0):
        self.node, self.index, self.default_value, self.links = node, index, value, []

    @property
    def is_linked(self):
        return bool(self.links)

    def value(self):
        if self.links:
            return self.links[0].from_socket.value()
        if self.node is None:
            return self.default_value
        return self.node.evaluate(self.index)


class Node:
    def __init__(self, kind, tree):
        self.kind, self.tree, self.id_data = kind, tree, tree
        self.operation, self.blend_type, self.mode, self.use_clamp = "ADD", "MIX", "RGB", False
        self.attribute_name, self.label = "", ""
        self.inputs = [Socket(None, i, (1.0, 1.0, 1.0, 1.0)) for i in range(3)]
        self.outputs = [Socket(self, i) for i in range(4)]

    def evaluate(self, index):
        ins = [s.value() for s in self.inputs]
        if self.kind == "ShaderNodeAttribute":
            return self.tree.vertex_linear
        if self.kind == "ShaderNodeSeparateColor":
            return ins[0][index]
        if self.kind == "ShaderNodeMath":
            a, b = ins[0], ins[1]
            result = {"MULTIPLY": a * b, "ADD": a + b, "SUBTRACT": a - b, "POWER": a ** b,
                      "LESS_THAN": float(a < b)}[self.operation]
            return max(0.0, min(1.0, result)) if self.use_clamp else result
        if self.kind == "ShaderNodeMixRGB":
            f, a, b = ins
            a, b = _rgb(a), _rgb(b)
            if self.blend_type == "MULTIPLY":
                return tuple(x * (1 - f + f * y) for x, y in zip(a, b)) + (1.0,)
            return tuple(x * (1 - f) + y * f for x, y in zip(a, b)) + (1.0,)
        raise AssertionError(self.kind)


def _rgb(v):
    return (v, v, v) if isinstance(v, float) else tuple(v[:3])


class Link:
    def __init__(self, from_socket, to_socket):
        self.from_socket, self.to_socket = from_socket, to_socket


class Tree:
    def __init__(self, vertex_linear):
        self.vertex_linear = vertex_linear
        self.links = SimpleNamespace(new=self._new, remove=self._remove)

    def _new(self, a, b):
        b.links = [Link(a, b)]

    def _remove(self, link):
        link.to_socket.links = []


class Nodes(list):
    def __init__(self, tree):
        super().__init__()
        self.tree = tree

    def new(self, kind):
        node = Node(kind, self.tree)
        self.append(node)
        return node


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


class Importer:
    def __init__(self, hal):
        self.hal = hal

    def _image_node(self, nodes, path, **kwargs):
        if not path or self.hal is None:
            return None
        node = nodes.new("ShaderNodeMath")
        node.evaluate = lambda index: self.hal
        return node


def material(tokens, hal=True):
    slots = [SimpleNamespace(role="hal_control", slot="TexSlot13", export_path="hal")] if hal else []
    return SimpleNamespace(shader_family="LayerBlend_V2", texture_slots=slots,
        decoded_feature_flags=SimpleNamespace(tokens=tokens))


def surface(tree, color=(0.5, 0.4, 0.3, 1.0), spec=(1.0, 1.0, 1.0, 1.0)):
    inputs = {"Base Color": Socket(None, 0, color), "Specular Tint": Socket(None, 0, spec)}
    return SimpleNamespace(inputs=inputs, id_data=tree)


class LayerBlendAOTests(unittest.TestCase):
    # LayerBlend_V2 GetLayerAttribs: AO = HueAoLumMap.g, times vertex blue under %WEAR_DIRT_AO_VERTEX,
    # then Albedo *= AO and Reflectance *= AO.
    def test_vertex_blue_and_hal_green_scale_colour_and_reflectance(self):
        raw_blue, hal_green = 0.6, 0.5
        tree = Tree((0.2, 0.3, srgb_to_linear(raw_blue), 1.0))
        nodes, principled = Nodes(tree), surface(tree)
        self.assertTrue(module.apply_layer_blend_ao(Importer((0.1, hal_green, 0.9)), nodes,
            material(["WEAR_DIRT_AO_VERTEX"]), principled))
        ao = raw_blue * hal_green
        for got, want in zip(principled.inputs["Base Color"].value()[:3], (0.5 * ao, 0.4 * ao, 0.3 * ao)):
            self.assertAlmostEqual(got, want, places=5)
        for got in principled.inputs["Specular Tint"].value()[:3]:
            self.assertAlmostEqual(got, ao, places=5)

    def test_linked_base_colour_keeps_its_source(self):
        tree = Tree((0.0, 0.0, srgb_to_linear(0.25), 1.0))
        nodes, principled = Nodes(tree), surface(tree)
        source = nodes.new("ShaderNodeMath")
        source.evaluate = lambda index: (0.8, 0.8, 0.8, 1.0)
        tree.links.new(source.outputs[0], principled.inputs["Base Color"])
        module.apply_layer_blend_ao(Importer(None), nodes, material(["WEAR_DIRT_AO_VERTEX"], hal=False), principled)
        for got in principled.inputs["Base Color"].value()[:3]:
            self.assertAlmostEqual(got, 0.8 * 0.25, places=5)

    def test_vertex_colour_is_ignored_without_the_token(self):
        tree = Tree((0.0, 0.0, srgb_to_linear(0.25), 1.0))
        nodes, principled = Nodes(tree), surface(tree)
        self.assertTrue(module.apply_layer_blend_ao(Importer((0.0, 0.5, 0.0)), nodes, material([]), principled))
        self.assertAlmostEqual(principled.inputs["Base Color"].value()[0], 0.5 * 0.5, places=5)

    def test_engine_f0_surface_scales_f0_not_specular_tint(self):
        # Under the engine F0 model (Use F0 = 1) Reflectance is the F0 input; Specular Tint is unused.
        tree = Tree((0.0, 0.0, 0.0, 1.0))
        nodes, principled = Nodes(tree), surface(tree)
        principled.inputs["F0"] = Socket(None, 0, (0.9, 0.6, 0.3, 1.0))
        principled.inputs["Use F0"] = Socket(None, 0, 1.0)
        self.assertTrue(module.apply_layer_blend_ao(Importer((0.0, 0.5, 0.0)), nodes, material([]), principled))
        for got, want in zip(principled.inputs["F0"].value()[:3], (0.45, 0.3, 0.15)):
            self.assertAlmostEqual(got, want, places=5)
        self.assertFalse(principled.inputs["Specular Tint"].is_linked)

    def test_nothing_to_apply_leaves_the_surface_alone(self):
        tree = Tree((0.0, 0.0, 0.0, 1.0))
        nodes, principled = Nodes(tree), surface(tree)
        self.assertFalse(module.apply_layer_blend_ao(Importer(None), nodes, material([], hal=False), principled))
        self.assertEqual(len(nodes), 0)
        other = material(["WEAR_DIRT_AO_VERTEX"])
        other.shader_family = "HardSurface"
        self.assertFalse(module.apply_layer_blend_ao(Importer((0, 0.5, 0)), nodes, other, principled))


if __name__ == "__main__":
    unittest.main()
