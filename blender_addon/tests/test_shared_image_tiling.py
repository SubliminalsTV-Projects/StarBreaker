"""Two layers that sample one image keep their own UV tiling.

core_hardsurface_m (m_kap_combat_light_core_02_01) BaseLayer3 and BaseLayer4 both
read polished_surface_02, at 10 and 15. ``_image_node`` reuses a node that samples
the same image, so ``_apply_uv_tiling`` gives a layer a node of its own when the
reused one already samples for another socket at another tiling.

Runs the add-on's real ``_image_node`` and ``_apply_uv_tiling`` in headless Blender
(skipped when Blender is not installed).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path(os.environ.get("BLENDER_BIN", r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"))

SCRIPT = textwrap.dedent(
    """
    import bpy, json, sys
    from pathlib import Path
    from types import SimpleNamespace
    sys.path.insert(0, {addon!r})
    from starbreaker_addon.runtime.importer import PackageImporter
    bpy.ops.wm.read_factory_settings(use_empty=True)
    png = Path({tmp!r}) / "polished_surface_02_diff_TEX0.png"
    image = bpy.data.images.new("src", 4, 4)
    image.filepath_raw = str(png)
    image.file_format = "PNG"
    image.save()
    importer = object.__new__(PackageImporter)
    importer.package = SimpleNamespace(resolve_path=lambda p: Path(p) if p else None)
    importer._package_uses_fps_weapon_pom_material_logic = lambda: False

    def scale(node):
        socket = node.inputs["Vector"]
        if not socket.is_linked:
            return 1.0
        return socket.links[0].from_node.inputs["Scale"].default_value[0]

    def layer(nodes, links, tile, row):
        node = importer._image_node(nodes, str(png), x=0, y=row, is_color=True)
        node = importer._apply_uv_tiling(nodes, links, node, tile, x=-320, y=row)
        mix = nodes.new("ShaderNodeMix")
        links.new(node.outputs[0], mix.inputs[0])
        return node

    out = {{}}
    for name, tiles in (("l3_l4", (10.0, 15.0)), ("same", (10.0, 10.0)), ("untiled_first", (1.0, 10.0))):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        first = layer(nt.nodes, nt.links, tiles[0], 0)
        second = layer(nt.nodes, nt.links, tiles[1], -300)
        out[name] = {{
            "nodes": len([n for n in nt.nodes if n.bl_idname == "ShaderNodeTexImage"]),
            "scales": [scale(first), scale(second)],
            "same_image": first.image == second.image,
        }}
    print("SB_RESULT", json.dumps(out))
    """
)


@unittest.skipUnless(BLENDER.exists(), "needs Blender 5.1 (BLENDER_BIN or the default install)")
class SharedImageTilingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "tiling.py"
            script.write_text(SCRIPT.format(addon=str(ADDON_ROOT), tmp=tmp), encoding="utf-8")
            run = subprocess.run(
                [str(BLENDER), "-b", "--factory-startup", "--python", str(script)],
                capture_output=True, text=True, timeout=300,
            )
        line = next((l for l in run.stdout.splitlines() if l.startswith("SB_RESULT")), None)
        if line is None:
            raise AssertionError(run.stdout[-2000:] + run.stderr[-2000:])
        cls.result = json.loads(line[len("SB_RESULT"):])

    def test_layers_3_and_4_keep_10_and_15(self) -> None:
        got = self.result["l3_l4"]
        self.assertEqual(got["nodes"], 2)
        self.assertEqual(got["scales"], [10.0, 15.0])
        self.assertTrue(got["same_image"])

    def test_one_tiling_shares_one_node(self) -> None:
        self.assertEqual(self.result["same"], {"nodes": 1, "scales": [10.0, 10.0], "same_image": True})

    def test_an_untiled_layer_stays_untiled(self) -> None:
        got = self.result["untiled_first"]
        self.assertEqual(got["nodes"], 2)
        self.assertEqual(got["scales"], [1.0, 10.0])


if __name__ == "__main__":
    unittest.main()
