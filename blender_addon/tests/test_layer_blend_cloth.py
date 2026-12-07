"""LayerBlend_V2 cloth amount against BlendLayers_BranchGradWear's accumulation."""

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest

ADDON_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADDON_ROOT))
for name, path in (
    ("starbreaker_addon", ADDON_ROOT / "starbreaker_addon"),
    ("starbreaker_addon.runtime", ADDON_ROOT / "starbreaker_addon" / "runtime"),
    ("starbreaker_addon.runtime.importer", ADDON_ROOT / "starbreaker_addon" / "runtime" / "importer"),
):
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package

from starbreaker_addon.runtime.importer import layer_blend_cloth as module  # noqa: E402
from starbreaker_addon.runtime.wear_utils import CLOTH_COMPLEMENT_START  # noqa: E402


class Socket:
    def __init__(self, node=None, value=0.0):
        self.node = node
        self.default_value = value
        self.source = None

    def value(self):
        if self.source is not None:
            return self.source.value()
        if self.node is None:
            return self.default_value
        a, b = (s.value() for s in self.node.inputs[:2])
        return {"ADD": a + b, "SUBTRACT": a - b, "MULTIPLY": a * b}[self.node.operation]


class Nodes(list):
    def __init__(self, mask):
        super().__init__()
        self.mask = mask
        self.id_data = SimpleNamespace(links=SimpleNamespace(new=lambda a, b: setattr(b, "source", a)))

    def new(self, kind):
        node = SimpleNamespace(kind=kind, operation=None, inputs=[Socket(), Socket()], label="")
        node.outputs = [Socket(node)]
        if kind == "ShaderNodeSeparateColor":
            node.outputs = [Socket(value=v) for v in self.mask]
        if kind == "ShaderNodeOutputAOV":
            value = Socket()
            node.inputs = {"Value": value}
        self.append(node)
        return node


class Importer:
    def __init__(self, wear=0.0):
        self.wear = wear
        self.wear_calls = []

    def _image_node(self, nodes, path, **kwargs):
        return SimpleNamespace(outputs=[Socket()]) if path else None

    def _apply_uv_tiling(self, nodes, links, image, *args, **kwargs):
        return image

    def _layered_wear_factor_socket(self, nodes, links, submaterial, **kwargs):
        self.wear_calls.append((kwargs["falloff"], kwargs["remap_start"]))
        return Socket(value=self.wear)


def layer(name, shading_model, falloff=None):
    params = [{"name": "ShadingModel", "value": str(shading_model)}]
    if falloff is not None:
        params.append({"name": "WearDirtBlendFalloff", "value": str(falloff)})
    return SimpleNamespace(name=name, resolved_material={"authored_public_params": params})


def material(base, wear=(0, 0, 0, 0), mask=True, missing=()):
    layers = [layer(f"BaseLayer{i + 1}", m) for i, m in enumerate(base)]
    layers += [layer(f"WearLayer{i + 1}", m) for i, m in enumerate(wear)]
    return SimpleNamespace(
        shader_family="LayerBlend_V2",
        layer_manifest=[entry for entry in layers if entry.name not in missing],
        texture_slots=[SimpleNamespace(role="blend_mask", export_path="mask")] if mask else [],
        public_params={},
    )


def amount(record, mask=(0, 0, 0), wear=0.0):
    nodes = Nodes(mask)
    importer = Importer(wear)
    aov = module.apply_layer_blend_cloth(importer, nodes, record)
    return aov, nodes, importer


class LayerBlendClothTests(unittest.TestCase):
    def test_no_cloth_layer_adds_nothing(self):
        aov, nodes, _ = amount(material((0, 1, 2, 0)))
        self.assertIsNone(aov)
        self.assertEqual(nodes, [])

    def test_all_cloth_is_a_constant_one(self):
        aov, _, _ = amount(material((4, 4, 4, 4), (4, 4, 4, 4)), mask=(0.3, 0.6, 0.2))
        self.assertEqual(aov.aov_name, "SB Cloth Amount")
        self.assertAlmostEqual(aov.inputs["Value"].value(), 1.0)

    def test_layers_weigh_front_to_back(self):
        record = material((0, 4, 0, 4), (0, 4, 0, 4))
        for r, g, b in ((1, 1, 1), (0, 1, 0), (0, 0, 1), (0, 0, 0), (0.2, 0.4, 0.6)):
            with self.subTest(mask=(r, g, b)):
                aov, _, _ = amount(record, mask=(r, g, b))
                expected = g * (1 - r) + (1 - r) * (1 - g) * (1 - b)
                self.assertAlmostEqual(aov.inputs["Value"].value(), expected)

    def test_each_layer_splits_by_its_own_wear(self):
        record = material((4, 0, 0, 0), (0, 0, 0, 0))
        record.layer_manifest[0] = layer("BaseLayer1", 4, falloff=0.3)
        aov, _, importer = amount(record, mask=(1, 0, 0), wear=0.25)
        self.assertAlmostEqual(aov.inputs["Value"].value(), 0.75)
        self.assertEqual(importer.wear_calls, [(0.3, 1 - CLOTH_COMPLEMENT_START)])

    def test_wear_layer_alone_is_cloth_only_where_worn(self):
        aov, _, importer = amount(material((0, 0, 0, 0), (0, 0, 0, 4)), mask=(0, 0, 0), wear=0.4)
        self.assertAlmostEqual(aov.inputs["Value"].value(), 0.4)
        self.assertEqual(importer.wear_calls, [(0.5, 0.0)], "the base layer's falloff and model")

    def test_an_empty_slot_takes_its_share(self):
        record = material((0, 4, 4, 4), (0, 4, 4, 4), missing=("BaseLayer1", "WearLayer1"))
        aov, _, _ = amount(record, mask=(0.5, 0, 0))
        self.assertAlmostEqual(aov.inputs["Value"].value(), 0.5)

    def test_without_a_blend_map_only_the_first_layer_draws(self):
        self.assertIsNone(amount(material((0, 4, 4, 4), mask=False))[0].inputs["Value"].source)
        aov, _, _ = amount(material((0, 4, 4, 4), mask=False))
        self.assertAlmostEqual(aov.inputs["Value"].value(), 0.0)
        aov, _, _ = amount(material((4, 0, 0, 0), mask=False))
        self.assertAlmostEqual(aov.inputs["Value"].value(), 1.0)

    def test_other_families_add_nothing(self):
        record = material((4, 4, 4, 4))
        record.shader_family = "HardSurface"
        self.assertIsNone(amount(record)[0])


if __name__ == "__main__":
    unittest.main()
