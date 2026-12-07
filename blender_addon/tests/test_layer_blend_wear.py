"""LayerBlend_V2 wear against GetLayerAttribs / BlendLayers_BranchGradWear.

wearAmt = saturate(objectWear - 0.95 x vertex red) (red only under %WEAR_DIRT_AO_VERTEX); each layer's
blendAlpha = Layer_RemapWear(AddBlendAlphaDetails(CalcBlendAlpha(WearMap, wearAmt, falloff_i), wearDetail),
model_i), with the WearMap (TexSlot11) at base UV, the wear detail map's red at base UV x 16 and no WearBlendBase. The wear group node is stood in for by wear_utils' reference.
"""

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

if "mathutils" not in sys.modules:  # constants imports it; nothing here uses it
    class Matrix(tuple):
        def inverted(self):
            return self

    sys.modules["mathutils"] = SimpleNamespace(Matrix=Matrix, Quaternion=tuple)

from starbreaker_addon.runtime.importer import layer_blend_wear as module  # noqa: E402
from starbreaker_addon.runtime.wear_utils import (  # noqa: E402
    CLOTH_COMPLEMENT_START, PAINT_PRIMER_START, add_blend_alpha_details, engine_wear_alpha, remap_wear,
)

MATH = {
    "MULTIPLY": lambda a, b: a * b, "SUBTRACT": lambda a, b: a - b, "ADD": lambda a, b: a + b,
    "POWER": lambda a, b: a ** b, "LESS_THAN": lambda a, b: float(a < b),
}


class Socket:
    def __init__(self, node=None, value=0.0, index=0):
        self.node, self.default_value, self.index, self.source = node, value, index, None

    def value(self):
        if self.source is not None:
            return self.source.value()
        if self.node is None:
            return self.default_value
        return self.node.evaluate(self.index)


class Node(SimpleNamespace):
    def evaluate(self, index):
        if self.kind == "ShaderNodeMath":
            result = MATH[self.operation](self.inputs[0].value(), self.inputs[1].value())
            return max(0.0, min(1.0, result)) if self.use_clamp else result
        if self.kind == "ShaderNodeSeparateColor":
            return self.inputs[0].value()[index]
        if self.kind == "ShaderNodeAttribute":
            if self.attribute_type == "OBJECT":
                return self.object_props.get(self.attribute_name, 0.0)
            return self.color
        if self.kind == "ShaderNodeGroup":
            get = {name: socket.value() for name, socket in self.inputs.items()}
            assert get["Use Vertex Colors"] == 0.0 and get["Use Damage"] == 0.0
            amount = max(0.0, min(1.0, max(get["Wear Blend Base"], get["Instance Wear"])))
            alpha = engine_wear_alpha(get["Blend Map"], amount, get["Blend Falloff"])
            if get["Use Wear Detail"]:
                alpha = add_blend_alpha_details(alpha, get["Wear Detail"])
            return remap_wear(alpha, get["Remap Start"])
        raise AssertionError(self.kind)


class Nodes(list):
    def __init__(self, vertex_color=(0.0, 0.0, 0.0, 1.0), object_props=None):
        super().__init__()
        self.vertex_color, self.object_props = vertex_color, object_props or {}
        self.id_data = SimpleNamespace(links=SimpleNamespace(new=lambda a, b: setattr(b, "source", a)))

    def new(self, kind):
        node = Node(kind=kind, label="", operation=None, use_clamp=False, id_data=self.id_data,
                    color=self.vertex_color, location=(0, 0), attribute_type="GEOMETRY",
                    attribute_name="", object_props=self.object_props)
        if kind == "ShaderNodeGroup":
            node.inputs = {name: Socket() for name in (
                "Blend Map", "Blend Falloff", "Wear Blend Base", "Instance Wear",
                "Use Vertex Colors", "Remap Start", "Use Damage", "Wear Detail", "Use Wear Detail")}
            node.outputs = {"Wear Factor": Socket(node)}
        elif kind == "ShaderNodeAttribute":
            node.inputs = []
            socket = Socket(node)
            node.outputs = {0: socket, "Color": socket, "Fac": socket}
        else:
            node.inputs = [Socket() for _ in range(2)]
            node.outputs = [Socket(node, index=i) for i in range(3)]
        self.append(node)
        return node


class Importer:
    def __init__(self, wear, wear_map=0.4, geometry_wear=False, detail=None):
        self.wear, self.wear_map, self.images = wear, wear_map, []
        self.geometry_wear, self.detail, self.tilings = geometry_wear, detail, []

    def _wear_strength(self):
        return self.wear

    def _geometry_wear_enabled(self):
        return self.geometry_wear

    def _image_node(self, nodes, path, **kwargs):
        self.images.append(path)
        if path == module.WEAR_DETAIL_EXPORT_PATH:
            # Not exported: no node. Exported: the map's RGB (red = wear detail).
            if self.detail is None:
                return None
            return SimpleNamespace(outputs=[Socket(value=(self.detail, 0.5, 0.5))])
        return SimpleNamespace(outputs=[Socket(value=self.wear_map)])

    def _apply_uv_tiling(self, nodes, links, image, tile, **kwargs):
        self.tilings.append(tile)
        return image

    def _ensure_runtime_wear_input_group(self):
        return object()

    def _set_socket_default(self, socket, value):
        socket.default_value = value

    def _link_group_input(self, links, source, group, name):
        links.new(source, group.inputs[name])


def layer(name, model=0, falloff=None):
    params = [{"name": "ShadingModel", "value": str(model)}]
    if falloff is not None:
        params.append({"name": "WearDirtBlendFalloff", "value": str(falloff)})
    return SimpleNamespace(name=name, resolved_material={"authored_public_params": params})


def material(tokens=(), wear_map=True):
    slots = [SimpleNamespace(slot="TexSlot11", role="wear_mask", export_path="wear")] if wear_map else []
    slots.append(SimpleNamespace(slot="TexSlot8", role="blend", export_path="hardsurface_blend"))
    return SimpleNamespace(
        shader_family="LayerBlend_V2", texture_slots=slots,
        decoded_feature_flags=SimpleNamespace(tokens=list(tokens)),
        layer_manifest=[layer("BaseLayer1", 0, 0.3), layer("BaseLayer2", 4, 0.8), layer("BaseLayer4", 2)],
    )


def srgb(c):
    return c * 12.92 if c < 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def linear(byte):
    return byte / 12.92 if byte < 0.04045 else ((byte + 0.055) / 1.055) ** 2.4


class LayerBlendWearTests(unittest.TestCase):
    def test_each_layer_wears_by_its_own_falloff_and_model(self):
        importer = Importer(wear=0.6, wear_map=0.4)
        alphas = module.layer_wear_alphas(importer, Nodes(), material())
        self.assertIsNone(alphas[2])
        expected = [
            engine_wear_alpha(0.4, 0.6, 0.3),
            remap_wear(engine_wear_alpha(0.4, 0.6, 0.8), 1 - CLOTH_COMPLEMENT_START),
            None,
            remap_wear(engine_wear_alpha(0.4, 0.6, 0.5), 1 - PAINT_PRIMER_START),
        ]
        for alpha, value in zip(alphas, expected):
            if value is None:
                continue
            self.assertAlmostEqual(alpha.value(), value)
        # TexSlot11, never the HardSurface TexSlot8 (and the detail map, not exported here).
        self.assertEqual(set(importer.images), {"wear", module.WEAR_DETAIL_EXPORT_PATH})

    def test_wear_detail_breaks_up_the_edge(self):
        # CalcBlendAlphaWithDetails: AddBlendAlphaDetails between CalcBlendAlpha and Layer_RemapWear, map at x16.
        importer = Importer(wear=0.6, wear_map=0.4, detail=0.3)
        alphas = module.layer_wear_alphas(importer, Nodes(), material())
        self.assertAlmostEqual(alphas[0].value(), add_blend_alpha_details(engine_wear_alpha(0.4, 0.6, 0.3), 0.3))
        self.assertAlmostEqual(alphas[1].value(), remap_wear(
            add_blend_alpha_details(engine_wear_alpha(0.4, 0.6, 0.8), 0.3), 1 - CLOTH_COMPLEMENT_START))
        self.assertEqual(set(importer.tilings), {16.0})

    def test_wear_detail_at_rest_changes_nothing(self):
        plain = module.layer_wear_alphas(Importer(wear=0.6), Nodes(), material())
        rest = module.layer_wear_alphas(Importer(wear=0.6, detail=0.5), Nodes(), material())
        for a, b in zip(plain, rest):
            if a is not None:
                self.assertAlmostEqual(a.value(), b.value())

    def test_add_blend_alpha_details(self):
        self.assertAlmostEqual(add_blend_alpha_details(0.4, 0.5), 0.4)
        self.assertAlmostEqual(add_blend_alpha_details(0.4, 1.0), 0.1)
        self.assertEqual(add_blend_alpha_details(0.4, 0.25), 1.0)
        self.assertEqual(add_blend_alpha_details(0.0, 0.0), 0.0)

    def test_no_wear_no_alphas(self):
        # CalcBlendAlpha is 0 everywhere at wearAmt 0; WearBlendBase does not enter LayerBlend.
        self.assertIsNone(module.layer_wear_alphas(Importer(wear=0.0), Nodes(), material()))

    def test_no_wear_map_no_alphas(self):
        self.assertIsNone(module.layer_wear_alphas(Importer(wear=0.8), Nodes(), material(wear_map=False)))

    def test_vertex_red_lowers_wear_only_under_the_token(self):
        red = 0.5
        nodes = Nodes(vertex_color=(linear(red), 0.9, 0.9, 0.2))
        amount = module.wear_amount(Importer(wear=0.7), nodes, material(tokens=["WEAR_DIRT_AO_VERTEX"]))
        self.assertAlmostEqual(amount.value(), 0.7 - 0.95 * red, places=5)
        # Without the token the vertex colour is not read at all (alpha never is).
        self.assertEqual(module.wear_amount(Importer(wear=0.7), Nodes(), material()), 0.7)

    def test_vertex_wear_clamps_at_zero(self):
        nodes = Nodes(vertex_color=(1.0, 0.0, 0.0, 1.0))
        amount = module.wear_amount(Importer(wear=0.3), nodes, material(tokens=["WEAR_DIRT_AO_VERTEX"]))
        self.assertEqual(amount.value(), 0.0)

    def test_stacked_wear_is_one_minus_decal_amount(self):
        # decalAmount = sum layerAlpha[i] * (1 - b_i); the GetLayerAlpha weights sum to 1.
        alphas = [Socket(value=0.6), None, Socket(value=0.2), Socket(value=1.0)]
        channels = [Socket(value=0.3), Socket(value=0.5), Socket(value=0.25)]
        weights, left = [], 1.0
        for channel in (0.3, 0.5, 0.25, 1.0):
            weights.append(channel * left)
            left -= weights[-1]
        decal_amount = sum(w * (1 - (a.value() if a else 0.0)) for w, a in zip(weights, alphas))
        self.assertAlmostEqual(module.stacked_wear(Nodes(), alphas, channels).value(), 1 - decal_amount)

    def test_without_blend_map_layer_one_has_all_the_weight(self):
        alpha = Socket(value=0.4)
        self.assertIs(module.stacked_wear(Nodes(), [alpha, None, None, None], None), alpha)

    def test_geometry_wear_toggle_reads_each_objects_wear(self):
        # objectWear from the object's stamped geometry Wear, not the scene strength.
        nodes = Nodes(object_props={module.PROP_GEOMETRY_WEAR: 0.15})
        importer = Importer(wear=0.9, geometry_wear=True)
        amount = module.wear_amount(importer, nodes, material())
        self.assertAlmostEqual(amount.value(), 0.15)
        alphas = module.layer_wear_alphas(importer, Nodes(object_props={module.PROP_GEOMETRY_WEAR: 0.15}), material())
        self.assertAlmostEqual(alphas[0].value(), engine_wear_alpha(0.4, 0.15, 0.3))

    def test_geometry_wear_toggle_with_vertex_wear(self):
        red = 0.1
        nodes = Nodes(vertex_color=(linear(red), 0, 0, 1), object_props={module.PROP_GEOMETRY_WEAR: 0.2})
        amount = module.wear_amount(Importer(wear=0.9, geometry_wear=True), nodes,
                                    material(tokens=["WEAR_DIRT_AO_VERTEX"]))
        self.assertAlmostEqual(amount.value(), 0.2 - 0.95 * red, places=5)

    def test_geometry_wear_toggle_unstamped_object_has_no_wear(self):
        # An object with no geometry Wear reads 0 (Blender's Attribute default), so nothing wears.
        amount = module.wear_amount(Importer(wear=0.9, geometry_wear=True), Nodes(), material())
        self.assertEqual(amount.value(), 0.0)

    def test_other_families_do_not_take_this_path(self):
        record = material()
        record.shader_family = "HardSurface"
        self.assertIsNone(module.layer_wear_alphas(Importer(wear=0.8), Nodes(), record))


if __name__ == "__main__":
    unittest.main()
