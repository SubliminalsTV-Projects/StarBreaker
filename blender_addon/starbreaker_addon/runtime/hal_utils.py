"""LayerBlend_V2 hue and luminance shift from the HueAoLumMap (HAL).

Star Engine (``LayerBlend_V2.cfxb`` ``GetLayerAttribs`` / ``BlendLayers_BranchGradWear``,
``layerLib.cfib`` ``Layer_ApplyLayerEffects`` / ``Layer_ApplyComplementWearAndHAL``):

* ``GetLayerAttribs`` reads the HAL map: hue shift = (HAL.r - 0.5) * 2,
  luminance shift = HAL.b * 2 (HAL.g is the AO, see ``layer_blend_ao``).
* ``Layer_ApplyLayerEffects`` runs on every layer before the blend. It always
  shifts Reflectance, and at zero wear it shifts Albedo the same way, both with
  a luminance range of 0.2 (``HAL_LUM_MAX_METAL`` / ``HAL_LUM_MAX_DIELECTRIC``).
* ``Layer_ApplyComplementWearAndHAL`` scales the colour by
  ``lumShift * lumMax + (1 - lumMax)``, saturates it, looks it up in the hue
  LUT (``Engine/EngineAssets/Textures/layerblendHueLUT.dds``, 8x8x16, linear;
  slices 0-7 for a positive shift, 8-15 for a negative one) with a linear
  clamped sampler, and blends toward the LUT colour by ``abs(hueShift)``.

The LUT is game data: the add-on never ships it. The exporter writes it next to
the package as an 8 x 128 strip, slice ``z`` in rows ``8z .. 8z+7`` from the
top, which is what :func:`strip_uv` addresses.
"""

from __future__ import annotations

import math
from typing import Sequence

HUE_LUT_RES = 8
HUE_LUT_DEPTH = 2 * HUE_LUT_RES
HAL_LUM_MAX = 0.2
HUE_LUT_EXPORT_PATH = "Engine/EngineAssets/Textures/layerblendHueLUT.png"

Color = tuple[float, float, float]
# lut[z][y][x] -> linear RGB, z in 0..15, y and x in 0..7.
Lut = Sequence[Sequence[Sequence[Sequence[float]]]]


def _saturate(value: float) -> float:
    return min(1.0, max(0.0, value))


def hal_shifts(hal_r: float, hal_b: float) -> tuple[float, float]:
    """(hue shift, luminance shift) from the HAL red and blue channels."""
    return (hal_r - 0.5) * 2.0, hal_b * 2.0


def luminance_scaled(color: Color, lum_shift: float, lum_max: float = HAL_LUM_MAX) -> Color:
    factor = lum_shift * lum_max + (1.0 - lum_max)
    return tuple(_saturate(channel * factor) for channel in color)


def lut_texel(color: Color, hue_shift: float) -> Color:
    """Texel-space (x, y, z) the engine's linear sampler lands on.

    ``coord = color * 7/8 + 1/16`` and ``coord.z = coord.z * 0.5 + 0.5 * (hueShift < 0)``;
    texel = coord * size - 0.5, so x = R * 7, y = G * 7, z = B * 7 (+ 8 when negative).
    """
    r, g, b = color
    return r * 7.0, g * 7.0, b * 7.0 + (HUE_LUT_RES if hue_shift < 0.0 else 0.0)


def sample_lut(lut: Lut, color: Color, hue_shift: float) -> Color:
    """Trilinear, clamped LUT lookup at the colour's texel."""
    x, y, z = lut_texel(color, hue_shift)

    def axis(value: float, size: int) -> tuple[int, int, float]:
        value = min(max(value, 0.0), size - 1.0)
        low = int(math.floor(value))
        high = min(low + 1, size - 1)
        return low, high, value - low

    x0, x1, fx = axis(x, HUE_LUT_RES)
    y0, y1, fy = axis(y, HUE_LUT_RES)
    z0, z1, fz = axis(z, HUE_LUT_DEPTH)
    out = []
    for c in range(3):
        def at(zi: int, yi: int) -> float:
            return lut[zi][yi][x0][c] * (1.0 - fx) + lut[zi][yi][x1][c] * fx

        def plane(zi: int) -> float:
            return at(zi, y0) * (1.0 - fy) + at(zi, y1) * fy

        out.append(plane(z0) * (1.0 - fz) + plane(z1) * fz)
    return tuple(out)


def apply_hal(lut: Lut, color: Color, hue_shift: float, lum_shift: float, lum_max: float = HAL_LUM_MAX) -> Color:
    """``Layer_ApplyComplementWearAndHAL`` with no complement wear."""
    with_lum = luminance_scaled(color, lum_shift, lum_max)
    looked_up = sample_lut(lut, with_lum, hue_shift)
    amount = abs(hue_shift)
    return tuple(a + (b - a) * amount for a, b in zip(with_lum, looked_up))


def strip_uv(x: float, y: float, z: int) -> tuple[float, float]:
    """Blender UV of texel (x, y) in slice ``z`` of the 8 x 128 strip image.

    Blender's v runs bottom-up; the strip's row 0 is the top of the image.
    """
    rows = HUE_LUT_RES * HUE_LUT_DEPTH
    return (x + 0.5) / HUE_LUT_RES, 1.0 - (z * HUE_LUT_RES + y + 0.5) / rows
