"""Tiled layers bake at the authored gloss mip their footprint selects (runtime/footprint_mips.py)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parents[1] / "starbreaker_addon/runtime/footprint_mips.py"
spec = importlib.util.spec_from_file_location("footprint_mips", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

# nylon_01 ddna gloss, measured from the exported chain: mean smoothness per authored mip.
NYLON_SMOOTHNESS = [0.933, 0.781, 0.684, 0.601, 0.566, 0.552, 0.551, 0.552]


class Inputs(dict):
    pass


class Node(dict):
    def __init__(self, image, tiling=None, uv_from=None):
        super().__init__()
        self.bl_idname = "ShaderNodeTexImage"
        self.name = "Image Texture"
        self.image = image
        vector = SimpleNamespace(is_linked=tiling is not None or uv_from is not None, links=[])
        if tiling is not None:
            mapping = SimpleNamespace(bl_idname="ShaderNodeMapping",
                                      inputs=Inputs(Scale=SimpleNamespace(default_value=(tiling, tiling, 1.0))))
            vector.links = [SimpleNamespace(from_node=mapping)]
        elif uv_from is not None:
            vector.links = [SimpleNamespace(from_node=SimpleNamespace(bl_idname=uv_from))]
        self.inputs = Inputs(Vector=vector)


def group(*nodes):
    return SimpleNamespace(bl_idname="ShaderNodeGroup", node_tree=SimpleNamespace(nodes=list(nodes)))


def image(path, width):
    return SimpleNamespace(filepath=path, library=None, size=(width, width),
                           colorspace_settings=SimpleNamespace(name="Non-Color"))


class FootprintMipTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        self.nylon = [str(root / f"nylon_01_ddna_roughness_TEX{i}.png") for i in range(8)]
        self.flat = [str(root / f"panel_gen_a_ddna_roughness_TEX{i}.png") for i in range(10)]
        for path in self.nylon + self.flat:
            Path(path).write_bytes(b"")
        self.widths = {p: 512 >> i for i, p in enumerate(self.nylon)}
        self.widths.update({p: 2048 >> i for i, p in enumerate(self.flat)})

    def tearDown(self):
        self.dir.cleanup()

    def load(self, path):
        return image(path, self.widths[path])

    def material(self, *nodes):
        return SimpleNamespace(name="core_fabric_m", node_tree=SimpleNamespace(nodes=list(nodes)))

    def test_nylon_tiled_60_times_bakes_at_mip_4(self):
        # core_fabric_m BaseLayer2: nylon_01 (512 px) tiled 60x into a 2048 bake covers 15 texels: mip 4.
        node = Node(image(self.nylon[0], 512), tiling=60.0)
        changed = module.select_footprint_mips([self.material(node)], 2048, load_image=self.load)
        self.assertEqual(changed, [("core_fabric_m", "nylon_01_ddna_roughness_TEX4.png", 4)])
        self.assertEqual(node.image.filepath, self.nylon[4])
        self.assertEqual(NYLON_SMOOTHNESS[4], 0.566)

    def test_flat_layer_is_unchanged(self):
        # One texel per bake texel: mip 0, the node keeps its image.
        original = image(self.flat[0], 2048)
        node = Node(original)
        changed = module.select_footprint_mips([self.material(node)], 2048, load_image=self.load)
        self.assertEqual(changed, [("core_fabric_m", "panel_gen_a_ddna_roughness_TEX0.png", 0)])
        self.assertIs(node.image, original)

    def test_rerun_starts_from_mip_0(self):
        node = Node(image(self.nylon[0], 512), tiling=60.0)
        module.select_footprint_mips([self.material(node)], 2048, load_image=self.load)
        module.select_footprint_mips([self.material(node)], 8192, load_image=self.load)
        self.assertEqual(node.image.filepath, self.nylon[2])  # 60 * 512 / 8192 = 3.75 -> mip 2

    def test_level_clamps_to_the_chain(self):
        node = Node(image(self.nylon[0], 512), tiling=4000.0)
        module.select_footprint_mips([self.material(node)], 512, load_image=self.load)
        self.assertEqual(node.image.filepath, self.nylon[-1])

    def test_other_images_are_left_alone(self):
        diffuse = image("nylon_01_diff_TEX0.png", 512)
        node = Node(diffuse, tiling=60.0)
        self.assertEqual(module.select_footprint_mips([self.material(node)], 2048, load_image=self.load), [])
        self.assertIs(node.image, diffuse)

    def test_gloss_inside_a_node_group_is_selected(self):
        node = Node(image(self.nylon[0], 512), tiling=60.0)
        changed = module.select_footprint_mips([self.material(group(node))], 2048, load_image=self.load)
        self.assertEqual(changed, [("core_fabric_m", "nylon_01_ddna_roughness_TEX4.png", 4)])
        self.assertEqual(node.image.filepath, self.nylon[4])

    def test_nested_groups_are_walked(self):
        node = Node(image(self.nylon[0], 512), tiling=60.0)
        module.select_footprint_mips([self.material(group(group(node)))], 2048, load_image=self.load)
        self.assertEqual(node.image.filepath, self.nylon[4])

    def test_a_group_shared_by_two_materials_counts_once(self):
        node = Node(image(self.nylon[0], 512), tiling=60.0)
        shared = group(node)
        materials = [self.material(shared), SimpleNamespace(name="arms_fabric_m",
                                                            node_tree=SimpleNamespace(nodes=[shared]))]
        changed = module.select_footprint_mips(materials, 2048, load_image=self.load)
        self.assertEqual(changed, [("core_fabric_m", "nylon_01_ddna_roughness_TEX4.png", 4)])

    def test_uv_from_a_group_input_is_left_at_mip_0_with_a_warning(self):
        # Inside a group the tiling can come from outside it: unknown here, so no mip is guessed.
        original = image(self.nylon[0], 512)
        node = Node(original, uv_from="NodeGroupInput")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            changed = module.select_footprint_mips([self.material(group(node))], 2048, load_image=self.load)
        self.assertEqual(changed, [("core_fabric_m", "nylon_01_ddna_roughness_TEX0.png", 0)])
        self.assertIs(node.image, original)
        self.assertIn("tiling unknown", out.getvalue())

    def test_footprint_mip(self):
        self.assertEqual(module.footprint_mip(1.0, 2048, 2048), 0)
        self.assertEqual(module.footprint_mip(0.5, 2048, 2048), 0)
        self.assertEqual(module.footprint_mip(60.0, 512, 2048), 4)
        self.assertEqual(module.footprint_mip(15.0, 512, 2048), 2)
        self.assertEqual(module.footprint_mip(0.0, 512, 2048), 0)


if __name__ == "__main__":
    unittest.main()
