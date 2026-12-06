"""A DisplayScreen with nothing to show, drawn as an unpowered screen.

A screen's picture comes from its UI canvas (``$RenderToTexture``). With no
canvas bound and no image to stand in, there is no picture: the screen is off,
so it reads as the dark glass in front of the panel, not as a lit grey card.
"""

from __future__ import annotations

from typing import Any

UNPOWERED_SCREEN_COLOR = (0.005, 0.005, 0.006, 1.0)
UNPOWERED_SCREEN_ROUGHNESS = 0.1
UNPOWERED_SCREEN_LABEL = "StarBreaker Screen (off)"


def build_unpowered_screen(nodes: Any, location: tuple[float, float]) -> Any:
    """Add the dark-glass surface and return its shader output."""
    glass = nodes.new("ShaderNodeBsdfPrincipled")
    glass.location = location
    glass.label = UNPOWERED_SCREEN_LABEL
    glass.inputs["Base Color"].default_value = UNPOWERED_SCREEN_COLOR
    glass.inputs["Roughness"].default_value = UNPOWERED_SCREEN_ROUGHNESS
    return glass.outputs[0]
