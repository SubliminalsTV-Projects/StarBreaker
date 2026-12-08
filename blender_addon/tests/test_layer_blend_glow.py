"""LayerBlend_V2 glow against GetLayerAttribs: Glow x layerAlpha[0]^2 x layer 1's worn colour."""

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

from starbreaker_addon.runtime.importer import layer_blend_glow as module  # noqa: E402
from starbreaker_addon.runtime.wear_utils import CLOTH_COMPLEMENT_START  # noqa: E402


def _value(v):
    return v.value() if isinstance(v, Socket) else v


class Socket:
    def __init__(self, node=None, value=0.0, index=0):
        self.node, self.default_value, self.index, self.source, self.links = node, value, index, None, []

    def value(self):
        if self.source is not None:
            return self.source.value()
        if self.node is None:
            return self.default_value
        node = self.node
        args = [s.value() for s in node.inputs_list]
        if node.kind == "ShaderNodeMixRGB":
            f, a, b = args
            mix = (lambda x, y: x * y) if node.blend_type == "MULTIPLY" else (lambda x, y: x + (y - x) * f)
            return tuple(mix(x, y) for x, y in zip(a, b))
        if node.kind == "ShaderNodeVectorMath":
            return tuple(c * args[1] for c in args[0])
        if node.kind == "ShaderNodeMath":
            return args[0] * args[1]
        if node.kind == "ShaderNodeSeparateColor":
            return args[0][self.index]
        raise AssertionError(node.kind)


class Inputs(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            return self[{"Scale": 1}[key]]
        return list.__getitem__(self, key)


class Nodes(list):
    def __init__(self, mask):
        super().__init__()
        self.mask = mask

        def link(a, b):
            b.source = a
            b.links.append(SimpleNamespace(a=a))
        self.id_data = SimpleNamespace(links=SimpleNamespace(new=link))

    def new(self, kind):
        node = SimpleNamespace(kind=kind, label="", operation=None, blend_type="MIX", mode=None, id_data=self.id_data)
        count = {"ShaderNodeMixRGB": 3, "ShaderNodeSeparateColor": 1}.get(kind, 2)
        node.inputs_list = Inputs(Socket() for _ in range(count))
        node.inputs = node.inputs_list
        node.outputs = [Socket(node)] if kind != "ShaderNodeSeparateColor" else [Socket(node, index=i) for i in range(3)]
        self.append(node)
        return node


class Importer:
    def __init__(self, wear=0.0):
        self.wear = wear
        self.wear_calls = []

    def _image_node(self, nodes, path, **kwargs):
        return SimpleNamespace(outputs=[Socket(value=nodes.mask)]) if path else None

    def _apply_uv_tiling(self, nodes, links, image, *args, **kwargs):
        return image

    def _layered_wear_factor_socket(self, nodes, links, submaterial, **kwargs):
        self.wear_calls.append((kwargs["falloff"], kwargs["remap_start"]))
        return Socket(value=self.wear)


def layer(name, diffuse, shading_model=0, falloff=None):
    params = [{"name": "ShadingModel", "value": str(shading_model)}]
    if falloff is not None:
        params.append({"name": "WearDirtBlendFalloff", "value": str(falloff)})
    return SimpleNamespace(
        name=name, resolved_material={"authored_public_params": params},
        layer_snapshot={"diffuse": diffuse, "specular": (0.04, 0.04, 0.04)},
        tint_color=None, palette_channel=None, diffuse_export_path=None, uv_tiling=None,
    )


def material(glow="0.25", blend_map=True, wear=True, base_model=0):
    layers = [layer("BaseLayer1", (1.0, 0.2, 0.0), base_model, falloff=0.3), layer("BaseLayer2", (0.1, 0.1, 0.1))]
    if wear:
        layers.append(layer("WearLayer1", (0.0, 0.0, 1.0)))
    attributes = [{"name": "Glow", "value": glow}] if glow is not None else []
    return SimpleNamespace(
        shader_family="LayerBlend_V2",
        raw={"authored_attributes": attributes},
        decoded_feature_flags=SimpleNamespace(tokens=["NORMAL_MAP", "BLEND_MAP"] if blend_map else ["NORMAL_MAP"]),
        layer_manifest=layers,
        texture_slots=[SimpleNamespace(role="blend_mask", export_path="mask")],
        public_params={},
    )


def surface():
    inputs = {"Emission Color": Socket(value=(0.0, 0.0, 0.0)), "Emission Strength": Socket(value=0.0)}
    links = SimpleNamespace(remove=lambda link: None, new=lambda a, b: setattr(b, "source", a))
    return SimpleNamespace(inputs=inputs, id_data=SimpleNamespace(links=links))


def emit(record, mask=(1.0, 0.0, 0.0), wear=0.0):
    nodes, importer, out = Nodes(mask), Importer(wear), surface()
    applied = module.apply_layer_blend_glow(importer, nodes, record, None, out)
    return applied, out, importer


class LayerBlendGlowTests(unittest.TestCase):
    def assertColor(self, actual, expected):
        for a, e in zip(actual, expected):
            self.assertAlmostEqual(a, e, places=6)

    def test_glow_is_the_strength_and_layer_one_the_colour(self):
        applied, out, _ = emit(material())
        self.assertTrue(applied)
        self.assertAlmostEqual(out.inputs["Emission Strength"].default_value, 25.0)  # 400 * 0.25^2
        self.assertColor(_value(out.inputs["Emission Color"]), (1.0, 0.2, 0.0))

    def test_layer_one_weighs_in_squared(self):
        _, out, _ = emit(material(), mask=(0.5, 0.9, 0.9))
        self.assertColor(_value(out.inputs["Emission Color"]), (0.25, 0.05, 0.0))

    def test_layer_one_wears_by_its_own_falloff_and_model(self):
        _, out, importer = emit(material(base_model=4), wear=0.25)
        self.assertColor(_value(out.inputs["Emission Color"]), (0.75, 0.15, 0.25))
        self.assertEqual(importer.wear_calls, [(0.3, 1 - CLOTH_COMPLEMENT_START)])

    def test_without_a_blend_map_layer_one_is_whole(self):
        _, out, _ = emit(material(blend_map=False), mask=(0.0, 0.0, 0.0))
        self.assertColor(_value(out.inputs["Emission Color"]), (1.0, 0.2, 0.0))

    def test_no_glow_no_emission(self):
        for glow in (None, "0"):
            applied, out, _ = emit(material(glow=glow))
            self.assertFalse(applied)
            self.assertEqual(out.inputs["Emission Strength"].default_value, 0.0)

    def test_other_families_do_not_glow(self):
        record = material()
        record.shader_family = "HardSurface"
        self.assertFalse(emit(record)[0])

    def test_pathless_layer_one_glows_its_tint(self):
        # Artimex Chairman's Club face01_m: BaseLayer1 has no Path; reference shot 07 glows its tint.
        record = material()
        record.layer_manifest = [entry for entry in record.layer_manifest if entry.name != "BaseLayer1"]
        record.pathless_layers = [SimpleNamespace(
            name="BaseLayer1", resolved_material={}, layer_snapshot={}, tint_color=(0.27, 0.0137, 0.0),
            palette_channel=None, diffuse_export_path=None, uv_tiling=61.8)]
        applied, out, importer = emit(record, mask=(0.5, 0.0, 0.0), wear=0.0)
        self.assertTrue(applied)
        self.assertColor(_value(out.inputs["Emission Color"]), (0.0675, 0.003425, 0.0))  # tint x 0.5^2
        self.assertEqual(importer.wear_calls, [(0.5, 0.0)])  # Layer.cfxb defaults: falloff 0.5, Standard

    def test_without_layer_one_there_is_still_no_glow(self):
        record = material()
        record.layer_manifest = [entry for entry in record.layer_manifest if entry.name != "BaseLayer1"]
        self.assertFalse(emit(record)[0])


if __name__ == "__main__":
    unittest.main()
