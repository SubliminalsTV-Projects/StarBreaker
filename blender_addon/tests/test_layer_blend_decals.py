import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

SOURCE = Path(__file__).resolve().parents[1] / 'starbreaker_addon/runtime/importer/layer_blend_decals.py'
spec = importlib.util.spec_from_file_location('layer_blend_decals', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def material(family='LayerBlend_V2', tokens=('DECALS',), path='decal.png', params=None):
    return SimpleNamespace(shader_family=family, decoded_feature_flags=SimpleNamespace(tokens=tokens),
        texture_slots=[SimpleNamespace(slot='TexSlot9', export_path=path)], public_params=params or {})


class Socket:
    def __init__(self, node=None, value=0.0):
        self.node, self.default_value, self.source = node, value, None

    @property
    def is_linked(self):
        return self.source is not None

    @property
    def links(self):
        return [SimpleNamespace(from_socket=self.source)]

    def value(self):
        if self.source is not None:
            return self.source.value()
        if self.node is None:
            return self.default_value
        args = [s.value() for s in self.node.inputs]
        if self.node.kind == 'ShaderNodeMixRGB':
            f, a, b = args
            return tuple(x + (y - x) * f for x, y in zip(a, b))
        a, b = args
        return {'ADD': a + b, 'SUBTRACT': a - b, 'MULTIPLY': a * b}[self.node.operation]


class Nodes(list):
    def __init__(self):
        super().__init__()
        self.id_data = SimpleNamespace(links=SimpleNamespace(new=lambda a, b: setattr(b, 'source', a)))

    def new(self, kind):
        node = SimpleNamespace(kind=kind, operation=None, label='', id_data=self.id_data)
        node.inputs = [Socket() for _ in range(3 if kind == 'ShaderNodeMixRGB' else 2)]
        node.outputs = [Socket(node)]
        self.append(node)
        return node


def surface(nodes, roughness, f0):
    inputs = {'Roughness': Socket(value=roughness), 'F0': Socket(value=f0)}
    return SimpleNamespace(inputs=inputs, id_data=nodes.id_data)


class LayerBlendDecalTests(unittest.TestCase):
    def test_extracted_vertex_bgra_preserves_native_coordinates(self):
        rgba = (160 / 255, 37 / 255, 252 / 255, 1)
        self.assertEqual(module.decode_decal_coordinates(rgba), (2562 / 4095 * 4 - .5, 1532 / 4095 * 4 - .5, 0))

    def test_full_packed_range_and_axis_order(self):
        for u, v in ((0, 0), (4095, 4095), (256, 3072), (3072, 256)):
            packed = (u << 12) | v
            rgba = ((packed >> 16) / 255, ((packed >> 8) & 255) / 255, (packed & 255) / 255, 1)
            self.assertEqual(module.decode_decal_coordinates(rgba), (u / 4095 * 4 - .5, v / 4095 * 4 - .5, 0))

    def test_alpha_is_not_part_of_decal_coordinates(self):
        self.assertEqual(module.decode_decal_coordinates((.4, .5, .6, 0)), module.decode_decal_coordinates((.4, .5, .6, 1)))

    def test_decals_feature_enables_exported_slot(self):
        self.assertEqual(module.diffuse_decal_texture(material()).export_path, 'decal.png')

    def test_other_shader_and_vertex_wear_mode_are_not_decoded(self):
        for record in (material(family='Illum'), material(tokens=()), material(tokens=('DECALS', 'WEAR_DIRT_AO_VERTEX')), material(path=None)):
            self.assertIsNone(module.diffuse_decal_texture(record))

    def test_unrelated_mesh_is_untouched(self):
        self.assertFalse(module.prepare_decal_coordinates(SimpleNamespace(), SimpleNamespace(submaterials=[material(family='Illum')])))

    def test_decal_spec_is_linear_and_gloss_is_a_byte(self):
        spec, roughness = module.decal_terms(material(params={'DiffuseDecalSpec': '0.18116426,0.18116426,0.18116426',
                                                              'DiffuseDecalGloss': 186.054}))
        self.assertEqual(spec, (0.18116426,) * 3)
        self.assertAlmostEqual(roughness, 1 - 186.054 / 255)

    def test_decal_terms_default_to_layerblend_params(self):
        spec, roughness = module.decal_terms(material())
        self.assertEqual(spec, (0.04, 0.04, 0.04))
        self.assertAlmostEqual(roughness, 1 - 10 / 255)

    def test_decal_pulls_reflectance_and_smoothness_by_its_alpha(self):
        nodes = Nodes()
        out = surface(nodes, 0.2, (0.9, 0.5, 0.1, 1.0))
        alpha = Socket(value=0.25)
        module._lerp_input(nodes, out, 'Roughness', alpha, 0.8)
        module._lerp_input(nodes, out, 'F0', alpha, (0.1, 0.1, 0.1))
        self.assertAlmostEqual(out.inputs['Roughness'].value(), 0.2 * 0.75 + 0.8 * 0.25)
        for got, want in zip(out.inputs['F0'].value(), (0.7, 0.4, 0.1, 1.0)):
            self.assertAlmostEqual(got, want)

    def test_missing_color_does_not_invent_decal_coordinates(self):
        obj = SimpleNamespace(data=SimpleNamespace(color_attributes={}))
        self.assertFalse(module.prepare_decal_coordinates(obj, SimpleNamespace(submaterials=[material()])))


if __name__ == '__main__':
    unittest.main()
