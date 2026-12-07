"""LayerBlend_V2 retroreflective layers, as ``Layer_ApplyLayerEffects`` bends them.

``BlendLayers_BranchGradWear`` runs ``layerLib`` ``Layer_ApplyLayerEffects`` on each base layer (never a
wear layer) before it is blended. A layer authored ``ShadingModel`` 5 (``SHADING_RETROREFLECTIVE``) turns
its normal toward the camera and loses a little smoothness head on:

    NdotV     = saturate(dot(N_layer, ViewTS))
    N_layer   = normalize(lerp(N_layer, ViewTS, pow(NdotV, 0.2)))
    s_layer  *= 1 - 0.2 * NdotV * NdotV

so a near-mirror layer reflects back toward the camera. The blend then sums the layers' tangent-space
normals by weight (``LayerAttribs_MultiplyAdd``), rebuilds z (``LayerAttribs_BlendNormalize``:
``ReconstructNormalZ(xy)``) and lays the result on the material's shared normal under %NORMAL_MAP
(``LayerAttribs_AddMacroSurface``: ``AddDetailNormals(macro, blended)``).

The add-on does not read per-layer normal maps, so every layer normal is flat here and only a retro
layer tilts the blend: its weight is the layer's base share, ``layerAlpha_i * (1 - blendAlpha_i)``,
accumulated as :mod:`.layer_blend_cloth` does. In world space a flat layer normal is the vertex normal,
its tangent-space xy is the part of a vector off that normal, and ``AddDetailNormals`` is the shader's own
three-argument form with the vertex normal as up, so no tangent frame is needed.

Not ported: the deferred pass lights a pixel whose blended reflectance passes 0.25 as
``LIGHTINGMODEL_METAL`` (``fragLib``), and what that changes there is not read yet.
"""

from __future__ import annotations

from typing import Any

from ..node_utils import _input_socket, _output_socket
from ..wear_utils import SHADING_RETROREFLECTIVE, layer_shading_model
from .layer_blend_cloth import layer_blend_amount_socket
from .node_math import NodeMath

RETRO_LABEL = "StarBreaker LayerBlend Retroreflective"
RETRO_NORMAL_GROUP = "StarBreaker Runtime Retroreflective Normal"
RETRO_NORMAL_SIGNATURE = "retroreflective_normal_v1"


def is_retroreflective_base(layer: Any) -> bool:
    """A base layer (``Layer_ApplyLayerEffects`` skips wear layers) authored ``ShadingModel`` 5."""
    return (layer is not None and str(getattr(layer, "name", "")).startswith("BaseLayer")
            and layer_shading_model(layer) == SHADING_RETROREFLECTIVE)


def retroreflective_smoothness(nodes: Any, smoothness: Any) -> Any:
    """``s * (1 - 0.2 * NdotV^2)``, NdotV on the (flat) layer normal."""
    g = NodeMath(nodes, nodes.id_data.links)
    geometry = nodes.new("ShaderNodeNewGeometry")
    geometry.label = RETRO_LABEL
    n_dot_v = g.math("MAXIMUM", g.math("MINIMUM", g.vec("DOT_PRODUCT", _output_socket(geometry, "Normal"),
                                                          _output_socket(geometry, "Incoming")), 1.0), 0.0)
    scale = g.math("SUBTRACT", 1.0, g.math("MULTIPLY", g.math("MULTIPLY", n_dot_v, n_dot_v), 0.2))
    return g.math("MULTIPLY", smoothness, scale, clamp=True)


def _retro(layer: Any) -> float:
    return 1.0 if is_retroreflective_base(layer) else 0.0


def apply_layer_blend_retro(importer: Any, nodes: Any, submaterial: Any, principled_group: Any) -> Any:
    """Feed the retro layers' blend weight to the principled group's ``Retro Amount``; returns the socket."""
    amount = layer_blend_amount_socket(importer, nodes, submaterial, _retro, RETRO_LABEL)
    target = _input_socket(principled_group, "Retro Amount")
    if amount is None or target is None:
        return None
    if isinstance(amount, float):
        target.default_value = amount
    else:
        nodes.id_data.links.new(amount, target)
    return amount


def ensure_retro_normal_group(importer: Any) -> Any:
    """``AddDetailNormals(N, ReconstructNormalZ(m * retro.xy))`` in world space; m 0 returns N unchanged."""
    tree, group_in, group_out = importer._begin_runtime_shared_group(
        RETRO_NORMAL_GROUP,
        signature=RETRO_NORMAL_SIGNATURE,
        inputs=[("Normal", "NodeSocketVector"), ("Retro Amount", "NodeSocketFloat")],
        outputs=[("Normal", "NodeSocketVector")],
    )
    if tree.get("starbreaker_runtime_built_signature") == RETRO_NORMAL_SIGNATURE:
        return tree
    nodes, links = tree.nodes, tree.links
    g = NodeMath(nodes, links)
    geometry = nodes.new("ShaderNodeNewGeometry")
    up, view = _output_socket(geometry, "Normal"), _output_socket(geometry, "Incoming")
    amount = _output_socket(group_in, "Retro Amount")

    # the retro layer's normal: the flat layer normal turned toward the view
    n_dot_v = g.math("MAXIMUM", g.math("MINIMUM", g.vec("DOT_PRODUCT", up, view), 1.0), 0.0)
    retro = g.vec("NORMALIZE", g.vlerp(up, view, g.math("POWER", n_dot_v, 0.2)))
    # its weighted xy, z rebuilt
    tangential = g.vec("SUBTRACT", retro, g.scale(up, g.vec("DOT_PRODUCT", retro, up)))
    xy = g.scale(tangential, amount)
    z = g.math("SQRT", g.math("MAXIMUM", g.math("SUBTRACT", 1.0, g.vec("DOT_PRODUCT", xy, xy)), 1e-6))
    detail = g.vec("ADD", xy, g.scale(up, z))
    # AddDetailNormals(vBase, vDetail, vUp)
    base = g.vec("ADD", _output_socket(group_in, "Normal"), up)
    mirrored = g.vec("SUBTRACT", g.scale(up, g.math("MULTIPLY", g.vec("DOT_PRODUCT", detail, up), 2.0)), detail)
    combined = g.vec("SUBTRACT", g.scale(base, g.vec("DOT_PRODUCT", base, mirrored)),
                     g.scale(mirrored, g.vec("DOT_PRODUCT", base, up)))
    links.new(g.vec("NORMALIZE", combined), group_out.inputs["Normal"])

    tree["starbreaker_runtime_built_signature"] = RETRO_NORMAL_SIGNATURE
    return tree
