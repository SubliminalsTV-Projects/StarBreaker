"""LayerBlend_V2 smoothness, as the engine builds it, inverted to Blender roughness.

Each layer's smoothness is its gloss texture x GlossMult x Shininess / 255 (``LayerAttribs_Unpack``,
``UnpackLayer``). ``BlendLayers_BranchGradWear`` blends the layers front to back by the blend map; without
``%BLEND_MAP`` only the first layer is drawn. With ``%NORMAL_MAP`` the result is then multiplied by the
material's own shared gloss map, the TexSlot3 ddna alpha (``LayerAttribs_AddMacroSurface(attribs,
vSharedNormals, fSharedGloss, 0)``: ``Smoothness *= macroSmoothness``), before any decal. Roughness is
1 - smoothness (ShadeLib ``GlossToRoughness``).

A retroreflective base layer (``ShadingModel`` 5) scales its smoothness by ``1 - 0.2 * NdotV^2`` first
(``layer_blend_retro``).

Given each base layer's wear alpha (``layer_blend_wear``), each layer's smoothness is first
``lerp(base_i, wear_i, blendAlpha_i)``, as ``BlendLayers_BranchGradWear`` weighs it, and the one
worn roughness comes back as the base with no separate wear roughness.
"""

from __future__ import annotations


def _math(nodes, operation, first, second=0.0, *, clamp=False):
    node = nodes.new("ShaderNodeMath")
    node.operation = operation
    node.use_clamp = clamp
    node.label = "StarBreaker LayerBlend Gloss"
    for target, source in zip(node.inputs, (first, second)):
        if isinstance(source, (int, float)):
            target.default_value = source
        else:
            node.id_data.links.new(source, target)
    return node.outputs[0]


def _layer_smoothness(importer, nodes, layer, row):
    texture = layer.roughness_texture
    path = (texture.export_path if texture else None) or layer.roughness_export_path
    is_smoothness = texture is not None and texture.alpha_semantic == "smoothness"
    if not path:
        texture = next((t for t in layer.texture_slots if t.alpha_semantic == "smoothness" and t.export_path), None)
        path = texture.export_path if texture else None
        is_smoothness = texture is not None
    image = importer._image_node(nodes, path, x=-1100, y=row, is_color=False)
    smoothness = 1.0
    if image is not None:
        image = importer._apply_uv_tiling(nodes, image.id_data.links,
            image, layer.uv_tiling if layer.uv_tiling is not None else 1.0, x=-1300, y=row)
        if is_smoothness:
            smoothness = image.outputs[1]
        else:
            squared = _math(nodes, "MULTIPLY", image.outputs[0], image.outputs[0])
            smoothness = _math(nodes, "SUBTRACT", 1.0, squared, clamp=True)
    smoothness = _math(nodes, "MULTIPLY", smoothness, layer_gloss_factor(layer), clamp=True)
    if getattr(layer, "resolved_material", None):
        # imported here: this module also loads on its own, without its package
        from .layer_blend_retro import is_retroreflective_base, retroreflective_smoothness
        if is_retroreflective_base(layer):
            smoothness = retroreflective_smoothness(nodes, smoothness)
    return smoothness


def layer_gloss_factor(layer) -> float:
    """A layer's ``layerGloss`` (``Gloss_SSS_Falloff.x``): GlossMult x Shininess / 255.

    The shader multiplies smoothness by it (KNOWN). That the CPU fills it from the layer's GlossMult and
    Shininess is INFERRED. HardSurface (``LayerAttribs_ApplyTintsAndPalette``) and LayerBlend_V2 both use it.
    """
    if layer is None:
        return 1.0
    gloss = layer.gloss_mult if layer.gloss_mult is not None else 1.0
    shininess = (layer.layer_snapshot or {}).get("shininess")
    if shininess is not None:
        gloss *= max(0.0, min(1.0, float(shininess) / 255.0))
    return gloss


def scale_palette_gloss(nodes, palette_gloss_socket, palette_gloss_default, layer_gloss):
    """``ApplyPaletteParams``: ``Smoothness *= layerGloss * paletteGloss``. Returns (socket, default)."""
    if palette_gloss_socket is not None and layer_gloss != 1.0:
        palette_gloss_socket = _math(nodes, "MULTIPLY", palette_gloss_socket, layer_gloss)
    return palette_gloss_socket, palette_gloss_default * layer_gloss


def _tokens(submaterial):
    return {token.upper() for token in submaterial.decoded_feature_flags.tokens}


def _shared_smoothness(importer, nodes, submaterial):
    """The material's shared gloss (TexSlot3 ddna alpha) under ``%NORMAL_MAP``, or None."""
    if "NORMAL_MAP" not in _tokens(submaterial):
        return None
    texture = next((t for t in submaterial.derived_textures
                    if t.derived_from_texture_identity == "ddna_normal" and t.derived_from_semantic == "smoothness"
                    and t.value_transform == "sqrt_one_minus" and t.export_path), None)
    if texture is None:
        return None
    image = importer._image_node(nodes, texture.export_path, x=-1500, y=-1300, is_color=False)
    if image is None:
        return None
    squared = _math(nodes, "MULTIPLY", image.outputs[0], image.outputs[0])
    return _math(nodes, "SUBTRACT", 1.0, squared, clamp=True)


def _roughness(importer, nodes, smoothness, shared, row):
    if shared is not None:
        smoothness = _math(nodes, "MULTIPLY", smoothness, shared, clamp=True)
    return importer._invert_value_socket(nodes, smoothness, x=-100, y=row)


def _worn_smoothness(importer, nodes, base, wear, alpha, row):
    smoothness = _layer_smoothness(importer, nodes, base, row)
    if wear is None or alpha is None:
        return smoothness
    worn = _layer_smoothness(importer, nodes, wear, row - 800)
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "FLOAT"
    mix.label = "StarBreaker LayerBlend Gloss Wear"
    links = mix.id_data.links
    links.new(alpha, mix.inputs[0])
    links.new(smoothness, mix.inputs[2])
    links.new(worn, mix.inputs[3])
    return mix.outputs[0]


def _blend(importer, nodes, layers, channels, row, shared, wear_layers=None, wear_alphas=None):
    wear_layers = wear_layers or [None] * 4
    wear_alphas = wear_alphas or [None] * 4
    values = [_worn_smoothness(importer, nodes, layer, wear_layers[index], wear_alphas[index], row - index * 180)
              if layer is not None else None for index, layer in enumerate(layers)]
    result = values[3]
    for index in (2, 1, 0):
        if values[index] is None:
            continue
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "FLOAT"
        mix.label = "StarBreaker LayerBlend Gloss Mask"
        links = mix.id_data.links
        links.new(channels[index], mix.inputs[0])
        links.new(result, mix.inputs[2])
        links.new(values[index], mix.inputs[3])
        result = mix.outputs[0]
    return _roughness(importer, nodes, result, shared, row)


def build_layer_blend_roughness(importer, nodes, submaterial, wear_alphas=None):
    """(base, wear) roughness; with ``wear_alphas`` the base is worn per layer and wear is None."""
    if submaterial.shader_family != "LayerBlend_V2":
        return None
    indexed = {layer.name: layer for layer in submaterial.layer_manifest}
    base_layers = [indexed.get(f"BaseLayer{i}") for i in range(1, 5)]
    wear_layers = [indexed.get(f"WearLayer{i}") for i in range(1, 5)]
    if "BLEND_MAP" not in _tokens(submaterial):
        # Only the first layer is drawn.
        if base_layers[0] is None:
            return None
        shared = _shared_smoothness(importer, nodes, submaterial)
        if wear_alphas is not None:
            worn = _worn_smoothness(importer, nodes, base_layers[0], wear_layers[0], wear_alphas[0], -1000)
            return _roughness(importer, nodes, worn, shared, -1000), None
        base = _roughness(importer, nodes, _layer_smoothness(importer, nodes, base_layers[0], -1000), shared, -1000)
        wear = None
        if wear_layers[0] is not None:
            wear = _roughness(importer, nodes, _layer_smoothness(importer, nodes, wear_layers[0], -1800), shared, -1800)
        return base, wear
    if base_layers[3] is None:
        return None
    mask = next((t for t in submaterial.texture_slots if t.role == "blend_mask" and t.export_path), None)
    if mask is None:
        return None
    image = importer._image_node(nodes, mask.export_path, x=-1500, y=-500, is_color=False)
    if image is None:
        return None
    image = importer._apply_uv_tiling(nodes, image.id_data.links, image,
        float(submaterial.public_params.get("BlendMapTiling", 1.0)), x=-1700, y=-500)
    separate = nodes.new("ShaderNodeSeparateColor")
    separate.mode = "RGB"
    separate.id_data.links.new(image.outputs[0], separate.inputs[0])
    shared = _shared_smoothness(importer, nodes, submaterial)
    if wear_alphas is not None:
        return _blend(importer, nodes, base_layers, separate.outputs, -1000, shared, wear_layers, wear_alphas), None
    base = _blend(importer, nodes, base_layers, separate.outputs, -1000, shared)
    wear = None
    if wear_layers[3] is not None:
        wear = _blend(importer, nodes, wear_layers, separate.outputs, -1800, shared)
    return base, wear
