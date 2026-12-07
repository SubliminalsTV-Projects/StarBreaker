"""LayerBlend_V2 clear coat amount, as the engine accumulates it.

A layer authored ``ShadingModel`` 1 (ClearCoat) or 3 (ClearCoat Paint) carries a
clear coat (``layerLib`` ``LayerAttribs_Unpack``: ``attribs.ClearCoat`` is 1 for
``SHADING_CLEARCOAT`` and ``SHADING_CLEARCOAT_PAINT``). ``BlendLayers_BranchGradWear``
accumulates ``ClearCoat`` exactly as it does ``Cloth`` (``LayerAttribs_MultiplyAdd``),
so the amount is the same front-to-back, base-to-wear sum as
:mod:`.layer_blend_cloth`.

``fragLib`` ``MaterialAttribs_WriteGBuffer`` lights a pixel with any clear coat as
``LIGHTINGMODEL_CLEARCOAT`` (it wins over cloth) and stores the amount in
GBufferB.w. The deferred pass then adds, per direct light, ``ShadeLib``
``SpecularGGX``'s coat lobe on top of the base specular:

    clearCoat * NDF_GTR1(0.01, NdotH) * (0.25 / LdotH) * lerp(0.02, 1, F_Schlick(LdotH))

and for the environment (``MergedTiledShading``) lerps the specular toward the
mip-0 probe reflection:

    spec = lerp(spec * envFresnel.rgb, clearCoatProbe * SO, envFresnel.a * clearCoat)

Neither is the Principled coat (a GGX lobe with energy-conserving layering), so the
amount is only exposed: an AOV output named :data:`CLEARCOAT_AOV`, which feeds no
shader and leaves the render unchanged, for a bake to read.
"""

from __future__ import annotations

from typing import Any

from ..wear_utils import SHADING_CLEARCOAT, SHADING_CLEARCOAT_PAINT, layer_shading_model
from .layer_blend_cloth import add_amount_aov, layer_blend_amount_socket

CLEARCOAT_AOV = "SB ClearCoat Amount"
CLEARCOAT_LABEL = "StarBreaker LayerBlend ClearCoat"


def _clearcoat(layer: Any) -> float:
    if layer is None:
        return 0.0
    return 1.0 if layer_shading_model(layer) in (SHADING_CLEARCOAT, SHADING_CLEARCOAT_PAINT) else 0.0


def layer_blend_clearcoat_socket(importer: Any, nodes: Any, submaterial: Any) -> Any:
    """The per-pixel clear coat amount (a socket, or a float when constant); None when no layer has one."""
    return layer_blend_amount_socket(importer, nodes, submaterial, _clearcoat, CLEARCOAT_LABEL)


def apply_layer_blend_clearcoat(importer: Any, nodes: Any, submaterial: Any) -> Any:
    """Add the :data:`CLEARCOAT_AOV` output for a LayerBlend_V2 material with clear coat layers; returns the node."""
    amount = layer_blend_clearcoat_socket(importer, nodes, submaterial)
    if amount is None:
        return None
    return add_amount_aov(nodes, amount, CLEARCOAT_AOV, CLEARCOAT_LABEL, -2500)
