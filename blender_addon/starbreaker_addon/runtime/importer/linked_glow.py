"""Linked glow: the glow a light drives on the brushes it links.

ShadeLib ``CalculateEmissive(glowColour, matGlow, instGlow)`` emits
``glowColour * (Glow + instData.glow * GetPerInstanceGlowFactor())`` (KNOWN,
shader code). A light names the brushes it drives in its ``.soc`` entity,
``GeomLinks/LightGeomLink@BrushID``; scene.json carries those ids on the light
(``glow_link_brush_ids``) and each brush's id on its placement (``brush_id``).

The CPU code that fills ``instData.glow`` is not available. INFERRED from the
engine's names, not fitted to a render: the light color (white when
``linkIgnoresColor``) x its active state's intensity x
``miscParams.glowMultiplier``, with the per-instance factor ``.w`` = 1. Lights
that link the same brush add. The scene toggle ``SCENE_LINKED_GLOW_PROP``
turns it off, which restores the old name-based 0.35 strength for A/B.
"""

from __future__ import annotations

from typing import Any, Iterable

from ..constants import PROP_INSTANCE_GLOW, SCENE_LINKED_GLOW_PROP

Color3 = tuple[float, float, float]


def linked_glow_enabled(context: Any) -> bool:
    return bool(getattr(getattr(context, "scene", None), SCENE_LINKED_GLOW_PROP, True))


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
    """Store a placement's instance glow on its objects; the Illum material reads it per object."""
    for obj in objects:
        if glow is not None:
            obj[PROP_INSTANCE_GLOW] = list(glow)
        elif PROP_INSTANCE_GLOW in obj:
            del obj[PROP_INSTANCE_GLOW]


def link_instance_glow(nodes: Any, links: Any, shader_group: Any) -> None:
    """Feed the object's instance glow into the Illum group's ``Instance Glow`` input."""
    target = shader_group.inputs.get("Instance Glow")
    if target is None:
        return
    attribute = nodes.new("ShaderNodeAttribute")
    attribute.attribute_type = "OBJECT"
    attribute.attribute_name = PROP_INSTANCE_GLOW
    attribute.label = "StarBreaker Linked Glow (INFERRED)"
    attribute.location = (-120, -520)
    links.new(attribute.outputs["Color"], target)
