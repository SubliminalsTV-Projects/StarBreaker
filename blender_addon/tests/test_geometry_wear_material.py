"""A LayerBlend_V2 material builds end to end with Geometry Wear on.

Only a material that wears reaches the layered wear builder's per-layer wear (``wear_alphas``), and
with the scene's wear strength at 0 nothing wears: Geometry Wear on (``starbreaker_use_geometry_wear``)
is what a bake turns on. This builds one through the add-on's real ``PackageImporter`` from a small
package written on the fly: a ``%BLEND_MAP`` LayerBlend_V2 sidecar with a WearMap (TexSlot11), a
blend mask and four base and wear layers, its textures 4x4 PNGs.

Runs in headless Blender (skipped when Blender is not installed).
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
    import bpy, json, sys, traceback
    from pathlib import Path
    sys.path.insert(0, {addon!r})
    import starbreaker_addon
    starbreaker_addon.register()
    from starbreaker_addon.manifest import MaterialSidecar, PackageBundle
    from starbreaker_addon.runtime.constants import SCENE_GEOMETRY_WEAR_PROP
    from starbreaker_addon.runtime.importer import PackageImporter

    root = Path({tmp!r})
    package_dir = root / "Packages" / "wear test"
    package_dir.mkdir(parents=True)
    textures = root / "Data" / "textures"
    textures.mkdir(parents=True)

    def png(name, rgba):
        image = bpy.data.images.new(name, 4, 4, alpha=True)
        image.pixels = list(rgba) * 16
        image.filepath_raw = str(textures / f"{{name}}_TEX0.png")
        image.file_format = "PNG"
        image.save()
        return f"Data/textures/{{name}}_TEX0.png"

    wear, blend, diffuse = png("wear", (0.5, 0.5, 0.5, 1)), png("blend", (0.6, 0.3, 0.2, 1)), png("layer_diff", (0.8, 0.8, 0.8, 1))
    (package_dir / "scene.json").write_text(json.dumps({{"version": 1, "package_rule": {{"package_dir": "Packages/wear test"}},
        "root_entity": {{"entity_name": "wear_test"}}, "children": []}}))
    (package_dir / "palettes.json").write_text(json.dumps({{"version": 1, "palettes": {{}}}}))
    (package_dir / "liveries.json").write_text(json.dumps({{"version": 1, "liveries": {{}}}}))

    def layer(name, tint):
        attributes = [("Name", name), ("TintColor", tint), ("WearTint", "1,1,1"), ("UVTiling", "4"),
                      ("GlossMult", "1"), ("WearGloss", "1")]
        return {{"name": name, "authored_attributes": [{{"name": k, "value": v}} for k, v in attributes],
                "diffuse_export_path": diffuse, "texture_slots": [{{"role": "diffuse", "slot": "TexSlot1", "export_path": diffuse}}]}}

    submaterial = {{
        "index": 0, "submaterial_name": "fabric_m", "shader": "LayerBlend_V2", "shader_family": "LayerBlend_V2",
        "decoded_feature_flags": {{"tokens": ["BLEND_MAP"]}},
        "texture_slots": [{{"slot": "TexSlot11", "role": "wear_mask", "export_path": wear}},
                          {{"slot": "TexSlot12", "role": "blend_mask", "export_path": blend}}],
        "layer_manifest": [layer(f"BaseLayer{{i}}", "0.5,0.5,0.5") for i in range(1, 5)]
                          + [layer(f"WearLayer{{i}}", "0.1,0.05,0.02") for i in range(1, 5)],
        "public_params": {{"BlendMapTiling": 1}},
    }}
    sidecar_path = root / "Data" / "m_wear_test.materials.json"
    sidecar_path.write_text(json.dumps({{"version": 1, "submaterials": [submaterial]}}))

    setattr(bpy.context.scene, SCENE_GEOMETRY_WEAR_PROP, True)
    importer = PackageImporter(bpy.context, PackageBundle.load(package_dir / "scene.json"))
    sidecar = MaterialSidecar.from_file(sidecar_path)

    def walk(tree, seen):
        for node in tree.nodes:
            yield node
            if node.bl_idname == "ShaderNodeGroup" and node.node_tree and node.node_tree.name not in seen:
                seen.add(node.node_tree.name)
                yield from walk(node.node_tree, seen)

    try:
        material = importer.material_for_submaterial("Data/m_wear_test.materials.json", sidecar, sidecar.submaterials[0], None)
    except Exception:
        print("SB_RESULT", json.dumps({{"error": traceback.format_exc()}}))
    else:
        nodes = list(walk(material.node_tree, set()))
        print("SB_RESULT", json.dumps({{
            "attributes": sorted(n.attribute_name for n in nodes if n.bl_idname == "ShaderNodeAttribute"),
            "images": sorted({{n.image.name for n in nodes if n.bl_idname == "ShaderNodeTexImage" and n.image}}),
            "wear_nodes": sum(1 for n in nodes if n.label == "StarBreaker LayerBlend Wear"),
        }}))
    """
)


@unittest.skipUnless(BLENDER.exists(), "needs Blender 5.1 (BLENDER_BIN or the default install)")
class GeometryWearMaterialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "wear.py"
            script.write_text(SCRIPT.format(addon=str(ADDON_ROOT), tmp=str(Path(tmp) / "pkg")), encoding="utf-8")
            run = subprocess.run(
                [str(BLENDER), "-b", "--factory-startup", "--python", str(script)],
                capture_output=True, text=True, timeout=300,
            )
        line = next((l for l in run.stdout.splitlines() if l.startswith("SB_RESULT")), None)
        if line is None:
            raise AssertionError(run.stdout[-2000:] + run.stderr[-2000:])
        cls.result = json.loads(line[len("SB_RESULT"):])

    def test_the_material_builds(self) -> None:
        self.assertNotIn("error", self.result, self.result.get("error"))

    def test_each_object_wears_by_its_geometry_wear(self) -> None:
        self.assertIn("starbreaker_geometry_wear", self.result.get("attributes", []))

    def test_the_wear_and_blend_maps_drive_the_layers(self) -> None:
        self.assertLessEqual({"wear", "blend", "layer_diff"}, set(self.result.get("images", [])))
        self.assertGreater(self.result.get("wear_nodes", 0), 0)


if __name__ == "__main__":
    unittest.main()
