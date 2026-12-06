"""Illum colour terms, as the engine's ``Illum.cfxb`` material callback sets them.

Star Engine (``Illum.cfxb`` ``GetMaterialAttribs``):

* ``Albedo = diffuseMap.rgb * MatDifColor.rgb`` (the diffuse texture is sRGB);
* ``Reflectance = MatSpecColor.rgb * specularMap.rgb`` (an RGB F0; the specular
  texture is sRGB-decoded too);
* ``Smoothness = MatSpecColor.w * smoothnessMap`` (the gloss map).
* ``%BLENDLAYER``: layer 2 takes ``BlendLayer2DiffuseColor``,
  ``BlendLayer2SpecularColor`` and ``BlendLayer2Glossiness / 255`` the same way.

MatDifColor / MatSpecColor are the material's authored ``Diffuse`` /
``Specular`` and ``Shininess / 255``. An omitted attribute takes the exporter's
default (``mtl.rs`` ``parse_sub_material``: Diffuse 1, Specular 0.04,
Shininess 128).

The engine keeps albedo and F0 apart. Principled has no F0 input, so
:func:`f0_to_principled` gives the dielectric IOR whose normal-incidence
reflectance is the F0's strongest channel, and a Specular Tint that scales it
back to the F0 colour; F0 0 turns the specular off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

Color = tuple[float, float, float]

DEFAULT_DIFFUSE: Color = (1.0, 1.0, 1.0)
DEFAULT_SPECULAR: Color = (0.04, 0.04, 0.04)
DEFAULT_SHININESS = 128.0
F0_EPSILON = 1e-5
F0_MAX = 0.98


@dataclass(frozen=True)
class IllumLayerTerms:
    diffuse: Color
    specular: Color
    smoothness: float


def parse_color(value: str | None, default: Color) -> Color:
    if value is None:
        return default
    try:
        parts = [float(v) for v in str(value).split(",")]
    except ValueError:
        return default
    return tuple(parts[:3]) if len(parts) >= 3 else default


def _float(value: str | None, default: float) -> float:
    try:
        return float(value) if value is not None else default
    except ValueError:
        return default


def primary_terms(authored: Mapping[str, str]) -> IllumLayerTerms:
    """MatDifColor, MatSpecColor.rgb and MatSpecColor.w from the authored attributes."""
    return IllumLayerTerms(
        diffuse=parse_color(authored.get("Diffuse"), DEFAULT_DIFFUSE),
        specular=parse_color(authored.get("Specular"), DEFAULT_SPECULAR),
        smoothness=_float(authored.get("Shininess"), DEFAULT_SHININESS) / 255.0,
    )


def blend_layer_terms(params: Mapping[str, str]) -> IllumLayerTerms:
    """``%BLENDLAYER`` layer 2 terms from the public params."""
    return IllumLayerTerms(
        diffuse=parse_color(params.get("BlendLayer2DiffuseColor"), DEFAULT_DIFFUSE),
        specular=parse_color(params.get("BlendLayer2SpecularColor"), DEFAULT_SPECULAR),
        smoothness=_float(params.get("BlendLayer2Glossiness"), DEFAULT_SHININESS) / 255.0,
    )


def scaled_roughness(roughness: float, smoothness_scale: float) -> float:
    """Roughness after ``Smoothness = scale * smoothnessMap`` (roughness = 1 - smoothness)."""
    return 1.0 - (1.0 - roughness) * smoothness_scale


def f0_to_principled(f0: Color) -> tuple[float, Color, float]:
    """(IOR, Specular Tint, Specular IOR Level) that make Principled's F0 equal ``f0``."""
    strongest = max(f0)
    root = math.sqrt(min(strongest, F0_MAX))
    ior = (1.0 + root) / (1.0 - root)
    tint = tuple(c / max(strongest, F0_EPSILON) for c in f0)
    return ior, tint, 0.5 if strongest > F0_EPSILON else 0.0


def principled_f0(ior: float, tint: Color, level: float) -> Color:
    """Principled's dielectric normal-incidence reflectance (inverse of :func:`f0_to_principled`)."""
    base = ((ior - 1.0) / (ior + 1.0)) ** 2 * 2.0 * level
    return tuple(base * c for c in tint)
