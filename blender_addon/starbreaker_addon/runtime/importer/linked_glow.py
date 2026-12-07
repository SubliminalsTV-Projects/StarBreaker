"""Linked glow: the glow a light drives on the brushes it links.

ShadeLib ``CalculateEmissive(glowColour, matGlow, instGlow)`` emits
``glowColour * (Glow + instData.glow * GetPerInstanceGlowFactor())`` (KNOWN,
shader code). Illum and HardSurface both call it, HardSurface with
``glowColour`` = the albedo. A light names the brushes it drives in its ``.soc`` entity,
``GeomLinks/LightGeomLink@BrushID``; scene.json carries those ids on the light
(``glow_link_brush_ids``) and each brush's id on its placement (``brush_id``).

The CPU code that fills ``instData.glow`` is not available. INFERRED from the
engine's names, not fitted to a render: the light color (white when
``linkIgnoresColor``) x its active state's intensity x
``miscParams.glowMultiplier``, with the per-instance factor ``.w`` = 1 on
materials flagged forward_rendering and 0 elsewhere (``takes_linked_glow``). Lights
that link the same brush add. The scene toggle ``SCENE_LINKED_GLOW_PROP``
turns it off, which restores the old name-based 0.35 strength for A/B.
"""

from __future__ import annotations

from typing import Any, Iterable

from ..constants import PROP_INSTANCE_GLOW, SCENE_LINKED_GLOW_ALL_PROP, SCENE_LINKED_GLOW_PROP

Color3 = tuple[float, float, float]

MTL_FLAG_FORWARD_RENDERING = 0x8000


def linked_glow_enabled(context: Any) -> bool:
    return bool(getattr(getattr(context, "scene", None), SCENE_LINKED_GLOW_PROP, True))


def takes_linked_glow(context: Any, submaterial: Any) -> bool:
    """Whether this material's per-instance glow factor (``GlowFactor.w``) is non-zero.

    The factor is a per-material constant filled by CPU code we do not have.
    INFERRED: it is 1 only for materials flagged forward_rendering
    (MtlFlags 0x8000), else 0. In the lift's palette exactly the two
    ``*_linked`` panels carry the flag, and Sub's screenshots show no glow on
    the cage's other materials. The flag is correlated, not dedicated: 3,440
    LayerBlend paints carry it too, so revisit this the first time a linked
    brush in another room disagrees with a screenshot. The scene toggle
    ``SCENE_LINKED_GLOW_ALL_PROP`` gives every material factor 1 for A/B.
    """
    if not linked_glow_enabled(context):
        return False
    if getattr(getattr(context, "scene", None), SCENE_LINKED_GLOW_ALL_PROP, False):
        return True
    raw = getattr(submaterial, "raw", None) or {}
    for attribute in raw.get("authored_attributes", []) or []:
        if isinstance(attribute, dict) and attribute.get("name") == "MtlFlags":
            try:
                return bool(int(attribute.get("value", 0)) & MTL_FLAG_FORWARD_RENDERING)
            except (TypeError, ValueError):
                return False
    return False


def _optional_float(value: Any, default: float) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def instance_glow_by_brush(lights: Iterable[Any]) -> dict[int, Color3]:
    """``instData.glow`` for each brush id that a light in ``lights`` links."""
    glow: dict[int, Color3] = {}
    for light in lights:
        raw = getattr(light, "raw", None) or {}
        brush_ids = [int(i) for i in raw.get("glow_link_brush_ids") or [] if isinstance(i, int)]
        if not brush_ids:
            continue
        color = (1.0, 1.0, 1.0) if raw.get("link_ignores_color") else tuple(light.color or (1.0, 1.0, 1.0))
        scale = _optional_float(light.intensity_raw, 0.0) * _optional_float(raw.get("glow_multiplier"), 1.0)
        for brush_id in brush_ids:
            r, g, b = glow.get(brush_id, (0.0, 0.0, 0.0))
            glow[brush_id] = (r + color[0] * scale, g + color[1] * scale, b + color[2] * scale)
    return glow


def stamp_instance_glow(objects: Iterable[Any], glow: Color3 | None) -> None:
    """Store a placement's instance glow on its objects; Illum and HardSurface materials read it per object."""
    for obj in objects:
        if glow is not None:
            obj[PROP_INSTANCE_GLOW] = list(glow)
        elif PROP_INSTANCE_GLOW in obj:
            del obj[PROP_INSTANCE_GLOW]


def link_instance_glow(nodes: Any, links: Any, shader_group: Any) -> None:
    """Feed the object's instance glow into a group's ``Instance Glow`` input (Illum, HardSurface)."""
    target = shader_group.inputs.get("Instance Glow")
    if target is None:
        return
    attribute = nodes.new("ShaderNodeAttribute")
    attribute.attribute_type = "OBJECT"
    attribute.attribute_name = PROP_INSTANCE_GLOW
    attribute.label = "StarBreaker Linked Glow (INFERRED)"
    attribute.location = (-120, -520)
    links.new(attribute.outputs["Color"], target)
