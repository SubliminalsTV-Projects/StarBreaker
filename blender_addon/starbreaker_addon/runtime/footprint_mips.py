"""Point each tiled layer's gloss at the authored mip one bake texel covers.

CIG bakes normal variance into the ddna gloss mips: a box filter keeps the mip-0 mean, the authored mips
lower it (KNOWN, measured: nylon_01 smoothness 0.933 at mip 0, 0.781, 0.684, 0.601, 0.566, 0.552 at
mip 5). On the GPU a layer tiled ``uv_tiling`` times, drawn into a target of ``bake_size`` texels per UV
unit, covers ``uv_tiling * width / bake_size`` of its own texels per target texel, so it reads mip
``log2`` of that. Cycles samples mip 0 only, so a baked ORM kept the mip-0 gloss and lost the bake.

The exporter writes the authored chain beside the exported level as ``..._ddna_roughness_TEX{n}.png``
(and lists it in the layer's ``mip_export_paths``). :func:`select_footprint_mips` re-points every such
gloss image node at the level its footprint selects, the nearest level to ``log2(footprint)`` (the GPU
blends the two around it). Call it once before baking, with the bake's texture size. It keeps each node's
original image path, so calling it again with another size starts from mip 0.

Gloss nodes inside node groups are re-pointed too, each group once however many materials use it. A
gloss node whose UV comes from anything but a Mapping node or nothing (a Group Input, say) has a tiling
this module cannot read: it is left at mip 0 with a printed warning, never guessed.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable, Iterable

PROP_MIP0_PATH = "starbreaker_gloss_mip0_path"

_GLOSS_LEVEL = re.compile(r"_ddna_roughness_TEX(\d+)\.png$", re.IGNORECASE)


def footprint_mip(uv_tiling: float, width: int, bake_size: int) -> int:
    """The mip a GPU reads for a layer tiled ``uv_tiling`` times, ``width`` texels wide, in a ``bake_size`` target."""
    if uv_tiling <= 0 or width <= 0 or bake_size <= 0:
        return 0
    footprint = uv_tiling * width / bake_size
    if footprint <= 1.0:
        return 0
    return max(0, round(math.log2(footprint)))


def gloss_mip_chain(path: str) -> list[str]:
    """``path`` and its lower authored levels on disk, in order; ``[path]`` if it is not a ddna gloss level."""
    match = _GLOSS_LEVEL.search(path)
    if match is None:
        return [path]
    chain = [path]
    level = int(match.group(1)) + 1
    while True:
        sibling = f"{path[:match.start()]}_ddna_roughness_TEX{level}.png"
        if not Path(sibling).is_file():
            return chain
        chain.append(sibling)
        level += 1


def node_uv_tiling(node: Any) -> float | None:
    """The UV scale a Mapping node feeds into this image node (``_apply_uv_tiling``); 1 if unlinked.

    None when the UV comes from any other node, whose tiling this cannot read.
    """
    vector = node.inputs.get("Vector") if hasattr(node.inputs, "get") else None
    if vector is None or not vector.is_linked:
        return 1.0
    source = vector.links[0].from_node
    if getattr(source, "bl_idname", "") != "ShaderNodeMapping":
        return None
    scale = source.inputs.get("Scale")
    return float(scale.default_value[0]) if scale is not None else 1.0


def select_footprint_mips(
    materials: Iterable[Any],
    bake_size: int,
    *,
    load_image: Callable[[str], Any] | None = None,
) -> list[tuple[str, str, int]]:
    """Re-point every gloss image node in ``materials`` at its footprint mip; returns (material, image, level)."""
    if load_image is None:
        import bpy

        def load_image(path: str) -> Any:
            return bpy.data.images.load(path, check_existing=True)

    changed: list[tuple[str, str, int]] = []
    seen_groups: set[int] = set()
    for material in materials:
        tree = getattr(material, "node_tree", None)
        if tree is None:
            continue
        for node in _image_nodes(tree, seen_groups):
            mip0 = node.get(PROP_MIP0_PATH) or _image_path(node.image)
            chain = gloss_mip_chain(mip0)
            if len(chain) < 2:
                continue
            node[PROP_MIP0_PATH] = mip0
            tiling = node_uv_tiling(node)
            if tiling is None:
                print(
                    f"StarBreaker: footprint mips: {material.name} / {node.name}: gloss UV is not a Mapping node, "
                    f"tiling unknown, left at mip 0"
                )
                tiling = 1.0
            width = int(load_image(mip0).size[0])
            level = min(footprint_mip(tiling, width, bake_size), len(chain) - 1)
            if _image_path(node.image) != chain[level]:
                colorspace = node.image.colorspace_settings.name
                image = load_image(chain[level])
                image.colorspace_settings.name = colorspace
                node.image = image
            changed.append((material.name, Path(chain[level]).name, level))
    return changed


def _image_nodes(tree: Any, seen_groups: set[int]) -> Iterable[Any]:
    """Every image node with an image in ``tree`` and the node groups under it, each group once."""
    for node in tree.nodes:
        kind = getattr(node, "bl_idname", "")
        if kind == "ShaderNodeTexImage" and getattr(node, "image", None) is not None:
            yield node
        elif kind == "ShaderNodeGroup" and getattr(node, "node_tree", None) is not None:
            if id(node.node_tree) in seen_groups:
                continue
            seen_groups.add(id(node.node_tree))
            yield from _image_nodes(node.node_tree, seen_groups)


def _image_path(image: Any) -> str:
    try:
        import bpy

        return bpy.path.abspath(image.filepath, library=image.library)
    except (ImportError, AttributeError):  # no Blender, or a test's stub bpy
        return image.filepath
