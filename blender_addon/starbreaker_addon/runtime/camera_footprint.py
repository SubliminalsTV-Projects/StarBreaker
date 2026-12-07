"""Size each material's footprint mips from what the scene camera sees of it.

:mod:`.footprint_mips` picks a tiled layer's gloss mip from the layer texels one target texel covers,
``uv_tiling * width / bake_size``, where ``bake_size`` is the target's texels per UV unit. A render's
target is the screen. So for a render, a material's ``bake_size`` is the screen pixels per unit of its
UV0 through the scene camera: the area-weighted median over its camera-facing triangles whose centers
are in frame. There is no occlusion test.

A node group shared by materials seen at different sizes takes the size of the last material
processed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .footprint_mips import PROP_MIP0_PATH, _image_nodes, _image_path, gloss_mip_chain, select_footprint_mips

# A bake size no layer's footprint exceeds 1 at: every gloss node back to mip 0.
MIP0_SIZE = 1 << 30

# The framing the mips were last sized for, so an update that changes nothing costs nothing.
_sized_for: tuple | None = None


def material_screen_density(scene: Any, depsgraph: Any, camera: Any) -> dict[str, float]:
    """Screen pixels per UV0 unit of each material the camera sees, by material name."""
    render = scene.render
    width = render.resolution_x * render.resolution_percentage / 100.0
    height = render.resolution_y * render.resolution_percentage / 100.0
    projection = np.array(camera.calc_matrix_camera(depsgraph, x=int(width), y=int(height)))
    view = np.array(camera.matrix_world.inverted())
    samples: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for obj in depsgraph.objects:
        if obj.type != "MESH":
            continue
        mesh = obj.to_mesh()
        try:
            if not mesh.uv_layers or not mesh.loop_triangles:
                continue
            _collect(obj, mesh, projection @ view, (width, height), samples)
        finally:
            obj.to_mesh_clear()
    return {name: _weighted_median(parts) for name, parts in samples.items()}


def apply_camera_footprint_mips(scene: Any, depsgraph: Any) -> list[tuple[str, str, int]]:
    """Re-point every seen material's gloss nodes at the mip its screen footprint selects."""
    import bpy

    if scene.camera is None:
        return []
    changed: list[tuple[str, str, int]] = []
    for name, size in material_screen_density(scene, depsgraph, scene.camera).items():
        material = bpy.data.materials.get(name)
        if material is None or material.library is not None:
            continue
        changed += select_footprint_mips([material], max(1, round(size)))
    return changed


def update_camera_footprint_mips(scene: Any, depsgraph: Any, *, force: bool = False) -> list | None:
    """Size the mips again when the camera framing changed or a rebuilt material is still at mip 0.

    None when there is nothing to do: no scene camera, or the same framing with every gloss node sized.
    """
    global _sized_for
    key = _framing(scene)
    if key is None or (not force and key == _sized_for and not _has_unsized_gloss()):
        return None
    _sized_for = key
    return apply_camera_footprint_mips(scene, depsgraph)


def reset_footprint_mips() -> list[tuple[str, str, int]]:
    """Every gloss node back to mip 0, as the material was built."""
    import bpy

    global _sized_for
    _sized_for = None
    return select_footprint_mips([m for m in bpy.data.materials if m.library is None], MIP0_SIZE)


def _framing(scene: Any) -> tuple | None:
    camera = scene.camera
    if camera is None:
        return None
    data, render = camera.data, scene.render
    lens = (data.type, data.lens, data.ortho_scale, data.sensor_fit, data.sensor_width, data.sensor_height,
            data.shift_x, data.shift_y)
    matrix = tuple(round(value, 6) for row in camera.matrix_world for value in row)
    return camera.name, matrix, lens, render.resolution_x, render.resolution_y, render.resolution_percentage


def _has_unsized_gloss() -> bool:
    """A gloss node with authored mips that was never sized: a material built or rebuilt since."""
    import bpy

    seen: set[int] = set()
    for material in bpy.data.materials:
        if material.library is not None or material.node_tree is None:
            continue
        for node in _image_nodes(material.node_tree, seen):
            if node.get(PROP_MIP0_PATH) is None and len(gloss_mip_chain(_image_path(node.image))) > 1:
                return True
    return False


def _collect(obj: Any, mesh: Any, clip: np.ndarray, size: tuple[float, float], samples: dict) -> None:
    tris = len(mesh.loop_triangles)
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = np.c_[co.reshape(-1, 3), np.ones(len(mesh.vertices))]
    verts = np.empty(tris * 3, dtype=np.int64)
    loops = np.empty(tris * 3, dtype=np.int64)
    slots = np.empty(tris, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", verts)
    mesh.loop_triangles.foreach_get("loops", loops)
    mesh.loop_triangles.foreach_get("material_index", slots)
    uv = np.empty(len(mesh.loops) * 2, dtype=np.float64)
    mesh.uv_layers[0].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)[loops].reshape(-1, 3, 2)

    clipped = co @ (clip @ np.array(obj.matrix_world)).T
    w = clipped[:, 3]
    in_front = (w > 1e-6)[verts.reshape(-1, 3)].all(axis=1)
    pixels = (clipped[:, :2] / np.where(w > 1e-6, w, 1.0)[:, None] + 1.0) * 0.5 * np.array(size)
    pixels = pixels[verts].reshape(-1, 3, 2)
    pixel_area = _signed_area(pixels)  # counter-clockwise on screen: facing the camera
    uv_area = np.abs(_signed_area(uv))
    center = pixels.mean(axis=1)
    in_frame = (center >= 0).all(axis=1) & (center[:, 0] <= size[0]) & (center[:, 1] <= size[1])
    keep = in_front & in_frame & (pixel_area > 0) & (uv_area > 1e-12)
    density = np.sqrt(pixel_area[keep] / uv_area[keep])
    weight = pixel_area[keep]
    materials = [slot.material for slot in obj.material_slots]
    for index in np.unique(slots[keep]):
        material = materials[index] if index < len(materials) else None
        if material is None:
            continue
        pick = slots[keep] == index
        samples.setdefault(material.original.name, []).append((density[pick], weight[pick]))


def _signed_area(points: np.ndarray) -> np.ndarray:
    a, b, c = points[:, 0], points[:, 1], points[:, 2]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))


def _weighted_median(parts: list[tuple[np.ndarray, np.ndarray]]) -> float:
    density = np.concatenate([d for d, _ in parts])
    weight = np.concatenate([w for _, w in parts])
    order = np.argsort(density)
    cumulative = np.cumsum(weight[order])
    return float(density[order][np.searchsorted(cumulative, cumulative[-1] / 2.0)])
