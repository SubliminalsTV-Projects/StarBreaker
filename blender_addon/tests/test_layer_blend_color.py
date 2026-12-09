import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "starbreaker_addon/runtime/importer/layer_blend_color.py"
spec = importlib.util.spec_from_file_location("layer_blend_color", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class LayerBlendColorTests(unittest.TestCase):
    SURFACE_INPUTS = ("Base Color", "Specular Tint", "Metallic", "F0", "Use F0")

    def _surface(self, id_data=None):
        return SimpleNamespace(id_data=id_data, inputs={key: SimpleNamespace(default_value=None) for key in self.SURFACE_INPUTS})

    def test_named_sparse_base_and_wear_layers_are_routed_independently(self):
        layers = [SimpleNamespace(index=i, name=name) for i, name in enumerate(
            ("BaseLayer2", "BaseLayer3", "BaseLayer4", "WearLayer2", "WearLayer3", "WearLayer4"))]
        links = SimpleNamespace(new=lambda *args: None)
        image = SimpleNamespace(outputs=[object()], id_data=SimpleNamespace(links=links))
        separate = SimpleNamespace(inputs=[object()], outputs=[object()] * 3, id_data=image.id_data)
        nodes = SimpleNamespace(new=lambda kind: separate)
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: image, _apply_uv_tiling=lambda nodes, links, image, *args, **kwargs: image)
        record = SimpleNamespace(shader_family="LayerBlend_V2", layer_manifest=layers,
            texture_slots=[SimpleNamespace(role="blend_mask", export_path="mask")], public_params={})
        surface = self._surface(image.id_data)
        with patch.object(module, "_blend_layers", return_value=((.1,) * 3, (.2,) * 3)) as blend:
            self.assertTrue(module.apply_layer_blend_color(importer, nodes, record, None, [.5] * 4, surface))
            self.assertEqual(blend.call_args_list[0].args[2], [None, *layers[:3]])
            self.assertEqual(blend.call_args_list[0].args[7], [None, *layers[3:]])
            self.assertEqual(blend.call_args_list[0].args[8], [.5] * 4)

    def test_surface_takes_albedo_and_f0_with_no_metallic(self):
        # The lighting takes Albedo and Reflectance as they are: Base Color = Albedo, Metallic 0, F0 = Reflectance.
        class Socket:
            pass

        def link(source, target):
            if not isinstance(source, Socket):
                raise TypeError("expected a NodeSocket")

        links = SimpleNamespace(new=link)
        image = SimpleNamespace(outputs=[Socket()], id_data=SimpleNamespace(links=links))
        separate = SimpleNamespace(inputs=[Socket()], outputs=[Socket()] * 3, id_data=image.id_data)
        nodes = SimpleNamespace(new=lambda kind: separate)
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: image, _apply_uv_tiling=lambda nodes, links, image, *args, **kwargs: image)
        record = SimpleNamespace(shader_family="LayerBlend_V2", layer_manifest=[SimpleNamespace(name="BaseLayer4")],
            texture_slots=[SimpleNamespace(role="blend_mask", export_path="mask")], public_params={})
        surface = self._surface(image.id_data)
        with patch.object(module, "_blend_layers", return_value=((.1, .2, .3), (.4, .5, .6))):
            self.assertTrue(module.apply_layer_blend_color(importer, nodes, record, None, None, surface))
        self.assertEqual(surface.inputs["Base Color"].default_value, (.1, .2, .3, 1.0))
        self.assertEqual(surface.inputs["F0"].default_value, (.4, .5, .6, 1.0))
        self.assertEqual(surface.inputs["Metallic"].default_value, 0.0)
        self.assertEqual(surface.inputs["Use F0"].default_value, 1.0)

    def test_a_linked_metallic_is_unlinked(self):
        # builders links its metallic guess before the colours; the engine model has no metallic, so it goes.
        removed = []
        old_link = object()
        tree = SimpleNamespace(links=SimpleNamespace(remove=removed.append, new=lambda *a: None))
        surface = self._surface(tree)
        surface.inputs["Metallic"].links = [old_link]
        module._set_input(surface, "Metallic", 0.0)
        self.assertEqual(removed, [old_link])
        self.assertEqual(surface.inputs["Metallic"].default_value, 0.0)

    def test_single_layer_without_blend_map_takes_the_layer_rules(self):
        # The Arlington's chrome (one metal layer on the palette, no %BLEND_MAP) shades BaseLayer1 alone.
        base = SimpleNamespace(name="BaseLayer1")
        wear = SimpleNamespace(name="WearLayer1")
        record = SimpleNamespace(shader_family="LayerBlend_V2", layer_manifest=[base, wear],
            texture_slots=[], public_params={})
        surface = self._surface()
        values = {id(base): ((.02, .02, .02), (.9, .9, .9)), id(wear): ((.2, .2, .2), (.5, .5, .5))}
        with patch.object(module, "_layer_color", side_effect=lambda importer, nodes, layer, palette, row, hal_shift=None: values[id(layer)]):
            self.assertTrue(module.apply_layer_blend_color(None, None, record, None, [0.0] * 4, surface))
        self.assertEqual(surface.inputs["Base Color"].default_value, (.02, .02, .02, 1.0))
        self.assertEqual(surface.inputs["F0"].default_value, (.9, .9, .9, 1.0))
        record.layer_manifest = [SimpleNamespace(name="BaseLayer1"), SimpleNamespace(name="BaseLayer2")]
        self.assertFalse(module.apply_layer_blend_color(None, None, record, None, None, surface))

    def test_hal_shifts_base_layers_but_not_wear_layers(self):
        # BlendLayers_BranchGradWear runs Layer_ApplyLayerEffects (the HAL) on the base layer only.
        base = SimpleNamespace(name="BaseLayer1")
        wear = SimpleNamespace(name="WearLayer1")
        record = SimpleNamespace(shader_family="LayerBlend_V2", layer_manifest=[base, wear],
            texture_slots=[], public_params={})
        hal = object()
        seen = {}

        def layer_color(importer, nodes, layer, palette, row, hal_shift=None):
            seen[layer.name] = hal_shift
            return (.5, .5, .5), (.5, .5, .5)

        with patch.object(module, "_layer_color", side_effect=layer_color):
            self.assertTrue(module.apply_layer_blend_color(None, None, record, None, [0.5] * 4, self._surface(), hal))
        self.assertEqual(seen, {"BaseLayer1": hal, "WearLayer1": None})

    def test_omitted_layer_preserves_remaining_mask_positions(self):
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None)
        layers = [None] + [SimpleNamespace(layer_snapshot={"diffuse": [v] * 3},
            tint_color=None, palette_channel=None, diffuse_export_path=None) for v in (.2, .3, .4)]
        for mask, expected in (((0, 1, 0), .2), ((0, 0, 1), .3), ((0, 0, 0), .4), ((1, 0, 0), .4)):
            with self.subTest(mask=mask):
                albedo, _ = module._blend_layers(importer, None, layers, mask, None, 0)
                self.assertEqual(albedo, (expected,) * 3)

    def test_tint_brings_its_hue_to_the_reflectance(self):
        # Xanthule (shot 19): anodized_metal_clearcoat, spec 1, gold tint, gives gold F0 at the layer's level.
        gold = module.tint_reflectance((1.0, 1.0, 1.0), (1.0, .314, .089))
        self.assertAlmostEqual(max(gold), 1.0)
        self.assertGreater(gold[0], gold[1])
        self.assertGreater(gold[1], gold[2])
        # Xanthule Tahn: iridescence_metal, spec .617, navy tint. The prediction for the settling shot.
        navy = module.tint_reflectance((.617,) * 3, (.070, .082, .175))
        for got, expected in zip(navy, (.247, .289, .617)):
            self.assertAlmostEqual(got, expected, places=3)
        # Shrike trim (shot 12): near-black neutral tints leave the reflectance as it is.
        for tint in ((.02, .02, .02), (.13, .13, .13)):
            for got, expected in zip(module.tint_reflectance((.254,) * 3, tint), (.254,) * 3):
                self.assertAlmostEqual(got, expected)
        self.assertEqual(module.tint_reflectance((.5, .5, .5), (0.0, 0.0, 0.0)), (.5, .5, .5))

    def test_layer_colour_folds_the_tint_by_tint_mode(self):
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None)

        def layer(mode):
            return SimpleNamespace(layer_snapshot={"diffuse": [1.0] * 3, "specular": [1.0] * 3},
                resolved_material={"authored_public_params": [{"name": "TintMode", "value": mode}]},
                tint_color=(1.0, .314, .089), palette_channel=None, diffuse_export_path=None)
        gold = module.tint_reflectance((1.0, 1.0, 1.0), (1.0, .314, .089))
        self.assertEqual(module._layer_color(importer, None, layer("0"), None, 0)[1], gold)
        self.assertEqual(module._layer_color(importer, None, layer("2"), None, 0)[1], gold)
        self.assertEqual(module._layer_color(importer, None, layer("1"), None, 0)[1], (1.0, 1.0, 1.0))

    @staticmethod
    def _pathless(name, tint):
        return SimpleNamespace(name=name, layer_snapshot={}, resolved_material={}, tint_color=tint,
            palette_channel=None, diffuse_export_path=None, uv_tiling=None)

    def test_pathless_layer_joins_the_albedo_but_not_the_reflectance(self):
        # No layer file: a white DiffRGB under the tint (shot 07); its SpecRGB is not in the shaders.
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None)
        layers = [self._pathless("BaseLayer1", (.27, .0137, 0.0))] + [
            SimpleNamespace(layer_snapshot={"diffuse": [v] * 3, "specular": [s] * 3}, resolved_material={},
                tint_color=None, palette_channel=None, diffuse_export_path=None) for v, s in ((.2, .5), (.3, .6), (.4, .9))]
        albedo, f0 = module._blend_layers(importer, None, layers, (1, 0, 0), None, 0, albedo_only=[True, False, False, False])
        self.assertEqual(albedo, (.27, .0137, 0.0))
        self.assertEqual(f0, (.9, .9, .9))
        albedo, f0 = module._blend_layers(importer, None, layers, (0, 1, 0), None, 0, albedo_only=[True, False, False, False])
        self.assertEqual((albedo, f0), ((.2,) * 3, (.5,) * 3))

    def test_pathless_layers_fill_the_stack(self):
        pathed = [SimpleNamespace(name=name) for name in ("BaseLayer2", "BaseLayer3", "BaseLayer4")]
        base1, wear2 = self._pathless("BaseLayer1", (1, 0, 0)), self._pathless("WearLayer2", (0, 1, 0))
        links = SimpleNamespace(new=lambda *args: None)
        image = SimpleNamespace(outputs=[object()], id_data=SimpleNamespace(links=links))
        separate = SimpleNamespace(inputs=[object()], outputs=[object()] * 3, id_data=image.id_data)
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: image, _apply_uv_tiling=lambda nodes, links, image, *args, **kwargs: image)
        record = SimpleNamespace(shader_family="LayerBlend_V2", layer_manifest=pathed, pathless_layers=[base1, wear2],
            texture_slots=[SimpleNamespace(role="blend_mask", export_path="mask")], public_params={})
        with patch.object(module, "_blend_layers", return_value=((.1,) * 3, (.2,) * 3)) as blend:
            self.assertTrue(module.apply_layer_blend_color(importer, SimpleNamespace(new=lambda kind: separate), record, None, None,
                self._surface(image.id_data)))
        args = blend.call_args_list[0].args
        self.assertEqual(args[2], [base1, *pathed])
        self.assertEqual(args[7], [None, wear2, None, None])
        self.assertEqual((args[9], args[10]), ([True, False, False, False], [False, True, False, False]))

    def test_a_pathless_layer_four_stays_as_before(self):
        # Layer 4 starts the stack; its Reflectance would be the engine's unknown default.
        record = SimpleNamespace(shader_family="LayerBlend_V2", pathless_layers=[self._pathless("BaseLayer4", (1, 1, 1))],
            layer_manifest=[SimpleNamespace(name=n) for n in ("BaseLayer1", "BaseLayer2", "BaseLayer3")],
            texture_slots=[SimpleNamespace(role="blend_mask", export_path="mask")], public_params={})
        self.assertFalse(module.apply_layer_blend_color(None, None, record, None, None, self._surface()))

    def setUp(self):
        def color_mix(nodes, factor, first, second, *, multiply=False):
            return tuple(a * b if multiply else a * (1 - factor) + b * factor for a, b in zip(first, second))
        self.mix_patch = patch.object(module, "_color_mix", color_mix)
        self.mix_patch.start()
        self.addCleanup(self.mix_patch.stop)

    def test_hal_shifts_albedo_and_reflectance(self):
        # Layer_ApplyLayerEffects shifts each layer's Albedo and Reflectance; nothing mixes them afterwards.
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None)
        shifted = []

        def hal_shift(color):
            shifted.append(tuple(color))
            return tuple(v * 0.5 for v in color)

        layer = SimpleNamespace(layer_snapshot={"diffuse": [.8] * 3, "specular": [.6] * 3},
            tint_color=None, palette_channel=None, diffuse_export_path=None)
        albedo, f0 = module._layer_color(importer, None, layer, None, 0, hal_shift)
        self.assertEqual(shifted, [(.8, .8, .8), (.6, .6, .6)])
        self.assertEqual(albedo, (.4, .4, .4))
        self.assertEqual(f0, (.3, .3, .3))

    def test_without_hal_the_layer_is_unchanged(self):
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None)
        layer = SimpleNamespace(layer_snapshot={"diffuse": [.8] * 3, "specular": [.6] * 3},
            tint_color=None, palette_channel=None, diffuse_export_path=None)
        self.assertEqual(module._layer_color(importer, None, layer, None, 0), ((.8, .8, .8), (.6, .6, .6)))

    def test_palette_multiplies_authored_tint_only_on_routed_layer(self):
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None,
            _palette_color_socket=lambda nodes, palette, channel, **kwargs: palette[channel],
            _palette_specular_socket=lambda nodes, palette, channel, **kwargs: (.04, .04, .04))
        palette = {"primary": (.04, .05, .053), "secondary": (.112, .112, .107)}
        layer = SimpleNamespace(layer_snapshot={"diffuse": [1, 1, 1], "specular": [.04] * 3},
            tint_color=(.533, .533, .533), palette_channel=SimpleNamespace(name="secondary"), diffuse_export_path=None)
        albedo, _ = module._layer_color(importer, None, layer, palette, 0)
        self.assertEqual(albedo, tuple(.533 * v for v in palette["secondary"]))
        layer.palette_channel = None
        albedo, _ = module._layer_color(importer, None, layer, palette, 0)
        self.assertEqual(albedo, (.533, .533, .533))

    def test_palette_specular_replaces_layer_specular_only_when_tint_mode_tints_specular(self):
        # paletteLib ApplyPaletteParams: tintSpecular swaps the layer specular for the palette's.
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None,
            _palette_color_socket=lambda nodes, palette, channel, **kwargs: (.1, .2, .3),
            _palette_specular_socket=lambda nodes, palette, channel, **kwargs: (.6, .4, .2))
        layer = SimpleNamespace(layer_snapshot={"diffuse": [1, 1, 1], "specular": [.5] * 3},
            resolved_material={"authored_public_params": [{"name": "TintMode", "value": "2"}]},
            tint_color=None, palette_channel=SimpleNamespace(name="primary"), diffuse_export_path=None)
        self.assertEqual(module._layer_color(importer, None, layer, {}, 0)[1], (.6, .4, .2))
        layer.resolved_material = {"authored_public_params": [{"name": "TintMode", "value": "1"}]}
        self.assertEqual(module._layer_color(importer, None, layer, {}, 0)[1], (.5, .5, .5))
        # Layer shader enum TintMode: Diffuse and Specular = 0, Diffuse only = 1, Specular only = 2.
        layer.resolved_material = {"authored_public_params": [{"name": "TintMode", "value": "0"}]}
        self.assertEqual(module._layer_color(importer, None, layer, {}, 0)[1], (.6, .4, .2))

    def test_each_blend_channel_preserves_its_layer_albedo_and_f0(self):
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None)
        layers = [SimpleNamespace(layer_snapshot={"diffuse": [v] * 3, "specular": [v / 2] * 3},
            tint_color=None, palette_channel=None, diffuse_export_path=None) for v in (.1, .2, .3, .4)]
        for mask, expected in (((1, 0, 0), .1), ((0, 1, 0), .2), ((0, 0, 1), .3), ((0, 0, 0), .4)):
            with self.subTest(mask=mask):
                albedo, f0 = module._blend_layers(importer, None, layers, mask, None, 0)
                self.assertEqual(albedo, (expected,) * 3)
                self.assertEqual(f0, (expected / 2,) * 3)

    def test_blend_matches_the_engine_stacked_weights(self):
        # GetLayerAlpha + LayerAttribs_MultiplyAdd: w_i = blend_i * (1 - sum of the weights above), w_4 = the rest.
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None)
        albedos, f0s = (.1, .5, .2, .9), (.04, .8, .3, .6)
        layers = [SimpleNamespace(layer_snapshot={"diffuse": [a] * 3, "specular": [f] * 3},
            tint_color=None, palette_channel=None, diffuse_export_path=None) for a, f in zip(albedos, f0s)]
        mask = (.3, .6, .25)
        weights, left = [], 1.0
        for channel in (*mask, 1.0):
            weights.append(channel * left)
            left -= weights[-1]
        albedo, f0 = module._blend_layers(importer, None, layers, mask, None, 0)
        self.assertAlmostEqual(albedo[0], sum(w * a for w, a in zip(weights, albedos)))
        self.assertAlmostEqual(f0[0], sum(w * f for w, f in zip(weights, f0s)))

    def test_each_layer_wears_by_its_own_alpha_before_the_stack(self):
        # BlendLayers_BranchGradWear: base i weighs layerAlpha[i] * (1 - b_i), wear i layerAlpha[i] * b_i.
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None)

        def layer(a, f):
            return SimpleNamespace(layer_snapshot={"diffuse": [a] * 3, "specular": [f] * 3},
                tint_color=None, palette_channel=None, diffuse_export_path=None)
        bases = [layer(a, f) for a, f in ((.1, .04), (.5, .8), (.2, .3), (.9, .6))]
        wears = [layer(a, f) for a, f in ((.7, .2), (.0, .1), (.4, .9), (.3, .05))]
        alphas = (.6, None, .25, 1.0)
        mask = (.3, .6, .25)
        weights, left = [], 1.0
        for channel in (*mask, 1.0):
            weights.append(channel * left)
            left -= weights[-1]
        albedo, f0 = module._blend_layers(importer, None, bases, mask, None, 0, None, wears, list(alphas))
        expect_albedo = expect_f0 = 0.0
        for w, base, wear, b in zip(weights, bases, wears, alphas):
            b = b or 0.0
            expect_albedo += w * ((1 - b) * base.layer_snapshot["diffuse"][0] + b * wear.layer_snapshot["diffuse"][0])
            expect_f0 += w * ((1 - b) * base.layer_snapshot["specular"][0] + b * wear.layer_snapshot["specular"][0])
        self.assertAlmostEqual(albedo[0], expect_albedo)
        self.assertAlmostEqual(f0[0], expect_f0)

    def test_metal_keeps_its_dark_albedo_and_colored_f0(self):
        # A metal is dark Albedo + bright, coloured Reflectance; nothing moves the F0 into the base colour.
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None)
        layer = SimpleNamespace(layer_snapshot={"diffuse": [0] * 3, "specular": [.8, .5, .2]},
            tint_color=None, palette_channel=None, diffuse_export_path=None)
        self.assertEqual(module._layer_color(importer, None, layer, None, 0), ((0, 0, 0), (.8, .5, .2)))

    def test_tint_mode_picks_what_the_layer_tint_reaches(self):
        # Layer.cfxb TintMode: Diffuse and Specular = 0, Diffuse only = 1, Specular only = 2.
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None)
        for mode, expected in (("0", ((.25, .125, .5), (.3, .15, .6))),
                               ("1", ((.25, .125, .5), (.6, .6, .6))),
                               ("2", ((.5, .5, .5), (.3, .15, .6)))):
            with self.subTest(mode=mode):
                layer = SimpleNamespace(layer_snapshot={"diffuse": [.5] * 3, "specular": [.6] * 3},
                    tint_color=(.5, .25, 1.0), palette_channel=None, diffuse_export_path=None,
                    resolved_material={"authored_public_params": [{"name": "TintMode", "value": mode}]})
                self.assertEqual(module._layer_color(importer, None, layer, None, 0), expected)

    def test_metal_reflectance_is_not_darkened_by_the_layer_tint(self):
        # R11 multiplied a tinted metal's reflectance by its layer tint. Sub withdrew it twice (12-05, 12-08):
        # "we want to stay true to the game". Asked again on 12-08, he said: "my instinct is telling me that
        # R11 had something within it that is what the game does. So nothing from R11 should have been
        # removed if it's stuff that the game does... I don't want it back. I just want a one-to-one
        # translation." He was told the hue half goes in and the darkening half stays out. The references
        # keep the tint's hue (Xanthule, shot 19) but never its darkening (Shrike trim, shot 12): a dark
        # tint must not dim the layer's reflectance.
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None)
        for mode in ("0", "2"):
            with self.subTest(mode=mode):
                layer = SimpleNamespace(layer_snapshot={"diffuse": [0] * 3, "specular": [.617] * 3, "metallic": 1},
                    tint_color=(.013, 0, .061), palette_channel=None, diffuse_export_path=None,
                    resolved_material={"authored_public_params": [{"name": "TintMode", "value": mode}]})
                albedo, f0 = module._layer_color(importer, None, layer, None, 0)
                self.assertAlmostEqual(max(f0), .617)

    def test_palette_follows_the_tint_mode_bits(self):
        # ApplyPaletteParams: tintDiffuse tints the Albedo, tintSpecular replaces the layer specular.
        importer = SimpleNamespace(_image_node=lambda *args, **kwargs: None,
            _palette_color_socket=lambda nodes, palette, channel, **kwargs: (.5, .5, .5),
            _palette_specular_socket=lambda nodes, palette, channel, **kwargs: (.6, .4, .2))
        for mode, expected in (("0", ((.5, .5, .5), (.6, .4, .2))),
                               ("1", ((.5, .5, .5), (.5, .5, .5))),
                               ("2", ((1, 1, 1), (.6, .4, .2)))):
            with self.subTest(mode=mode):
                layer = SimpleNamespace(layer_snapshot={"diffuse": [1] * 3, "specular": [.5] * 3},
                    tint_color=None, palette_channel=SimpleNamespace(name="primary"), diffuse_export_path=None,
                    resolved_material={"authored_public_params": [{"name": "TintMode", "value": mode}]})
                self.assertEqual(module._layer_color(importer, None, layer, {}, 0), expected)

    def test_bronze_keeps_colored_reflections_without_name_heuristics(self):
        layer = SimpleNamespace(layer_snapshot={"diffuse": [.147] * 3, "specular": [.2705, .1912, .0931], "metallic": 0})
        self.assertEqual(module.layer_finish_values(layer), ((.147, .147, .147), (.2705, .1912, .0931)))

    def test_white_specular_is_preserved(self):
        layer = SimpleNamespace(layer_snapshot={"diffuse": [0] * 3, "specular": [1] * 3, "metallic": 1})
        self.assertEqual(module.layer_finish_values(layer), ((0, 0, 0), (1, 1, 1)))

    def test_missing_snapshot_uses_neutral_surface_defaults(self):
        self.assertEqual(module.layer_finish_values(SimpleNamespace(layer_snapshot={})), ((1, 1, 1), (.04, .04, .04)))


if __name__ == "__main__":
    unittest.main()
