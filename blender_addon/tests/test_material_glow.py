"""An mtl's Glow reaches the shader as linear glow, ``400 * Glow^2``.

``common`` defines ``MaterialGlowToLinearGlow(m) = m * m * 400`` and its inverse
``LinearGlowToMaterialGlow(l) = sqrt(l) / 20``; the shaders hold linear glow in
``MatEmissiveColor.a``. In headless Blender, through the real ``PackageImporter``, an Illum and a
LayerBlend_V2 material carry ``400 * Glow^2`` as an unlinked constant on their Emission Strength (a
glTF export reads the socket's value and skips a linked one). The curve itself is checked in
``test_importer_utils``. Skipped when Blender is not installed.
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

ILLUM_GLOW = 0.25
LAYER_GLOW = 0.3

SCRIPT = textwrap.dedent(
    """
    import bpy, json, sys, traceback
    from pathlib import Path
    sys.path.insert(0, {addon!r})
    import starbreaker_addon
    starbreaker_addon.register()
    from starbreaker_addon.manifest import MaterialSidecar, PackageBundle
    from starbreaker_addon.runtime.importer import PackageImporter

    root = Path({tmp!r})
    package_dir = root / "Packages" / "glow test"
    package_dir.mkdir(parents=True)
    textures = root / "Data" / "textures"
    textures.mkdir(parents=True)
    image = bpy.data.images.new("glow_diff", 4, 4)
    image.filepath_raw = str(textures / "glow_diff_TEX0.png")
    image.file_format = "PNG"
    image.save()
    diffuse = "Data/textures/glow_diff_TEX0.png"
    (package_dir / "scene.json").write_text(json.dumps({{"version": 1, "package_rule": {{"package_dir": "Packages/glow test"}},
        "root_entity": {{"entity_name": "glow_test"}}, "children": []}}))
    (package_dir / "palettes.json").write_text(json.dumps({{"version": 1, "palettes": {{}}}}))
    (package_dir / "liveries.json").write_text(json.dumps({{"version": 1, "liveries": {{}}}}))

    def layer(name):
        return {{"name": name, "authored_attributes": [{{"name": "Name", "value": name}}, {{"name": "UVTiling", "value": "1"}}],
                "diffuse_export_path": diffuse, "texture_slots": [{{"role": "diffuse", "slot": "TexSlot1", "export_path": diffuse}}]}}

    def strengths(key, submaterial):
        path = root / "Data" / f"m_{{key}}.materials.json"
        path.write_text(json.dumps({{"version": 1, "submaterials": [submaterial]}}))
        sidecar = MaterialSidecar.from_file(path)
        material = importer.material_for_submaterial(f"Data/m_{{key}}.materials.json", sidecar, sidecar.submaterials[0], None)
        found = []
        for node in material.node_tree.nodes:
            socket = node.inputs.get("Emission Strength") if hasattr(node, "inputs") else None
            if socket is not None:
                found.append({{"node": node.name, "linked": socket.is_linked, "value": float(socket.default_value)}})
        return found

    result = {{}}
    try:
        importer = PackageImporter(bpy.context, PackageBundle.load(package_dir / "scene.json"))
        result["illum"] = strengths("illum", {{
            "index": 0, "submaterial_name": "bootlight_m", "shader": "Illum", "shader_family": "Illum",
            "decoded_feature_flags": {{"tokens": []}},
            "authored_attributes": [{{"name": "Glow", "value": "{illum_glow}"}}, {{"name": "Emissive", "value": "1,1,1"}}],
            "texture_slots": [{{"role": "diffuse", "slot": "TexSlot1", "export_path": diffuse}}], "public_params": {{}},
        }})
        result["layer"] = strengths("layer", {{
            "index": 0, "submaterial_name": "frame1_m", "shader": "LayerBlend_V2", "shader_family": "LayerBlend_V2",
            "decoded_feature_flags": {{"tokens": []}},
            "authored_attributes": [{{"name": "Glow", "value": "{layer_glow}"}}],
            "layer_manifest": [layer("BaseLayer1"), layer("WearLayer1")], "texture_slots": [], "public_params": {{}},
        }})
    except Exception:
        result["error"] = traceback.format_exc()
    print("SB_RESULT", json.dumps(result))
    """
)


@unittest.skipUnless(BLENDER.exists(), "needs Blender 5.1 (BLENDER_BIN or the default install)")
class MaterialGlowSocketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "glow.py"
            script.write_text(
                SCRIPT.format(addon=str(ADDON_ROOT), tmp=str(Path(tmp) / "pkg"), illum_glow=ILLUM_GLOW,
                              layer_glow=LAYER_GLOW),
                encoding="utf-8",
            )
            run = subprocess.run(
                [str(BLENDER), "-b", "--factory-startup", "--python", str(script)],
                capture_output=True, text=True, timeout=600,
            )
        line = next((l for l in run.stdout.splitlines() if l.startswith("SB_RESULT")), None)
        if line is None:
            raise AssertionError(run.stdout[-2000:] + run.stderr[-2000:])
        cls.result = json.loads(line[len("SB_RESULT"):])

    def test_it_runs(self) -> None:
        self.assertNotIn("error", self.result, self.result.get("error"))

    def assertLinearGlow(self, key: str, glow: float) -> None:
        expected = 400.0 * glow * glow
        matches = [s for s in self.result[key] if abs(s["value"] - expected) < 1e-4]
        self.assertTrue(matches, f"{key}: no Emission Strength of {expected}: {self.result[key]}")
        self.assertTrue(all(not s["linked"] for s in matches), f"{key}: the strength is linked: {matches}")
        self.assertFalse([s for s in self.result[key] if abs(s["value"] - glow) < 1e-6], f"{key}: raw Glow left")

    def test_illum_glow_is_linear_glow(self) -> None:
        self.assertLinearGlow("illum", ILLUM_GLOW)

    def test_layer_blend_glow_is_linear_glow(self) -> None:
        self.assertLinearGlow("layer", LAYER_GLOW)


if __name__ == "__main__":
    unittest.main()
