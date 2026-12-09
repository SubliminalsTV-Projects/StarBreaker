"""LayerBlend_V2 layer colours, as the engine builds them.

Each layer carries its own Albedo and Reflectance (F0) (layerLib ``LayerAttribs``): ``UnpackLayer`` and
paletteLib ``LayerAttribs_ApplyTintsAndPalette`` fill them, ``BlendLayers_BranchGradWear`` sums the
layers by their stacked blend weights, and the lighting takes both colours as they are. There is no
metallic term: a metal is a layer with a dark Albedo and a bright, coloured Reflectance. The surface
gets Base Color = Albedo, Metallic 0 and the F0 colour, which the Runtime Principled group turns into
IOR, Specular Tint and level (``engine_f0``).

Wear is per layer: ``BlendLayers_BranchGradWear`` weighs base layer i by ``layerAlpha[i] * (1 -
blendAlpha_i)`` and wear layer i by ``layerAlpha[i] * blendAlpha_i``, so each layer is
``lerp(base_i, wear_i, blendAlpha_i)`` before the stack (``layer_blend_wear``).

A layer authored with an empty Path (``pathless_layers``) has no layer file. The engine still blends
it: its Albedo is its tint over a white DiffRGB (reference shot 07, where such a layer's tint is the
glow colour). What the engine packs for its SpecRGB is not in the shaders, so it joins the Albedo mix
only and the Reflectance keeps the layers beneath it.
"""

from __future__ import annotations


def layer_finish_values(layer):
    """(diffuse, specular): the layer's authored Diffuse and Specular (DiffRGB / SpecRGB)."""
    snapshot = layer.layer_snapshot
    diffuse = tuple(float(v) for v in snapshot.get("diffuse", (1.0, 1.0, 1.0)))
    specular = tuple(float(v) for v in snapshot.get("specular", (.04, .04, .04)))
    return diffuse, specular


def layer_tint_mode(layer):
    params = getattr(layer, "resolved_material", {}).get("authored_public_params", [])
    return next((int(float(p["value"])) for p in params if p.get("name") == "TintMode"), 0)


def layer_tint_targets(layer):
    """(tints Albedo, takes the palette specular) for the layer's TintMode.

    Layer.cfxb declares the enum: Diffuse and Specular = 0, Diffuse only = 1, Specular only = 2. The
    shaders never branch on it; it decides what the engine folds into the layer's DiffRGB and which of
    ApplyPaletteParams' tintDiffuse / tintSpecular bits it sets. Where it tints the reflectance, the
    tint brings its hue only (:func:`tint_reflectance`).
    """
    mode = layer_tint_mode(layer)
    return mode != 2, mode != 1


def tint_reflectance(specular, tint):
    """The layer's SpecRGB with its tint folded in: the tint's hue at the layer's own reflectance.

    The engine folds the tint into SpecRGB on the CPU (``UnpackLayer`` only multiplies by SpecRGB), so
    the fold is not in the shaders. Chosen from the references (tower, 12-08): Xanthule (shot 19) needs
    the tint's hue, gold plates under a gold tint, while Shrike's trim (shot 12) needs a near-black
    neutral tint to leave the reflectance as it is, so neither no fold nor a full multiply fits. To be
    confirmed by the Xanthule Tahn shot, whose navy-tinted metal this predicts bright navy.

    The tint is divided by its Rec.709 luminance, so a neutral tint changes nothing; a channel the hue
    pushes past the layer's brightest channel scales the colour back down to it.
    """
    s = [float(v) for v in specular[:3]]
    t = [float(v) for v in tint[:3]]
    luminance = .2126 * t[0] + .7152 * t[1] + .0722 * t[2]
    if luminance <= 0.0:
        return tuple(s)
    out = [a * b / luminance for a, b in zip(s, t)]
    peak, cap = max(out), max(s)
    return tuple(v * cap / peak for v in out) if peak > cap else tuple(out)


def _connect(node, target, value):
    if isinstance(value, (tuple, list)):
        target.default_value = (*value[:3], 1.0)
    elif isinstance(value, (int, float)):
        target.default_value = value
    else:
        node.id_data.links.new(value, target)


def _color_mix(nodes, factor, first, second, *, multiply=False):
    node = nodes.new("ShaderNodeMixRGB")
    node.blend_type = "MULTIPLY" if multiply else "MIX"
    node.label = "StarBreaker LayerBlend Color"
    for socket, value in zip(node.inputs, (factor, first, second)):
        _connect(node, socket, value)
    return node.outputs[0]


def _set_input(surface, name, value):
    """Drive one surface input with ``value``, dropping whatever was linked to it before."""
    target = surface.inputs[name]
    for link in list(getattr(target, "links", None) or ()):
        surface.id_data.links.remove(link)
    _connect(surface, target, value)


def _layer_color(importer, nodes, layer, palette, row, hal_shift=None):
    """(Albedo, Reflectance) of one layer: ``UnpackLayer`` after ``LayerAttribs_ApplyTintsAndPalette``."""
    diffuse, specular = layer_finish_values(layer)
    tints_albedo, tints_reflectance = layer_tint_targets(layer)
    tint = layer.tint_color if layer.tint_color is not None else (1.0, 1.0, 1.0)
    color = _color_mix(nodes, 1.0, diffuse, tint if tints_albedo else (1.0, 1.0, 1.0), multiply=True)
    if tints_reflectance and layer.tint_color is not None:
        specular = tint_reflectance(specular, layer.tint_color)
    palette_specular = None
    if layer.palette_channel is not None and palette is not None:
        # ApplyPaletteParams: tintDiffuse tints the Albedo; tintSpecular replaces the layer specular.
        if tints_albedo:
            palette_color = importer._palette_color_socket(nodes, palette, layer.palette_channel.name, x=-1600, y=row)
            color = _color_mix(nodes, 1.0, color, palette_color, multiply=True)
        if tints_reflectance:
            palette_specular = importer._palette_specular_socket(
                nodes, palette, layer.palette_channel.name, x=-1600, y=row - 110)
    image = importer._image_node(nodes, layer.diffuse_export_path, x=-1400, y=row, is_color=True)
    if image is not None:
        image = importer._apply_uv_tiling(nodes, image.id_data.links, image,
            layer.uv_tiling if layer.uv_tiling is not None else 1.0, x=-1800, y=row)
        color = _color_mix(nodes, 1.0, color, image.outputs[0], multiply=True)
    reflectance = specular if palette_specular is None else palette_specular
    if hal_shift is not None:
        # Layer_ApplyLayerEffects: the HAL hue / luminance shift on Albedo and Reflectance, per layer.
        color = hal_shift(color)
        reflectance = hal_shift(reflectance)
    return color, reflectance


def _worn_color(importer, nodes, base, wear, alpha, palette, row, hal_shift=None, wear_albedo_only=False):
    """One layer's (Albedo, Reflectance): ``lerp(base, wear, blendAlpha)``.

    Wear layers skip the HAL: ``BlendLayers_BranchGradWear`` runs ``Layer_ApplyLayerEffects`` on base
    layers only. A missing alpha (or 0) leaves the base layer alone. A pathless wear layer
    (``wear_albedo_only``) wears the Albedo only.
    """
    albedo, reflectance = _layer_color(importer, nodes, base, palette, row, hal_shift)
    if wear is None or alpha is None or (isinstance(alpha, (int, float)) and alpha <= 0.0):
        return albedo, reflectance
    wear_albedo, wear_reflectance = _layer_color(importer, nodes, wear, palette, row - 1000)
    if wear_albedo_only:
        return _color_mix(nodes, alpha, albedo, wear_albedo), reflectance
    return _color_mix(nodes, alpha, albedo, wear_albedo), _color_mix(nodes, alpha, reflectance, wear_reflectance)


def _blend_layers(importer, nodes, layers, channels, palette, row, hal_shift=None, wear_layers=None, wear_alphas=None,
                  albedo_only=None, wear_albedo_only=None):
    """(Albedo, Reflectance) of the four-layer stack.

    ``GetLayerAlpha`` gives layer i the weight blendMap[i] x (1 - the weights above it), layer 4 the
    rest, and ``LayerAttribs_MultiplyAdd`` sums Albedo and Reflectance by those weights: the same as
    lerping from layer 4 up to layer 1 by each layer's blend channel. Each layer is first worn by its
    own alpha (:func:`_worn_color`).
    """
    wear_layers = wear_layers or [None] * 4
    wear_alphas = wear_alphas or [None] * 4
    albedo_only = albedo_only or [False] * 4
    wear_albedo_only = wear_albedo_only or [False] * 4
    values = [_worn_color(importer, nodes, layer, wear_layers[i], wear_alphas[i], palette, row - i * 220, hal_shift,
                          wear_albedo_only[i])
              if layer is not None else None for i, layer in enumerate(layers)]
    albedo, reflectance = values[3]
    for index in (2, 1, 0):
        if values[index] is None:
            continue
        albedo = _color_mix(nodes, channels[index], albedo, values[index][0])
        if not albedo_only[index]:
            reflectance = _color_mix(nodes, channels[index], reflectance, values[index][1])
    return albedo, reflectance


def _pathless_wear_alpha(importer, nodes, submaterial, layer, index):
    """``blendAlpha`` of a pathless base layer, by the Layer.cfxb defaults it falls back to."""
    from ..wear_utils import layer_shading_model, layer_wear_falloff, remap_start_for_shading_model
    from .layer_blend_wear import layer_wear_alpha
    return layer_wear_alpha(importer, nodes, submaterial, x=-1100, y=-5900 - index * 200,
        falloff=layer_wear_falloff(layer), remap_start=remap_start_for_shading_model(layer_shading_model(layer)))


def apply_layer_blend_color(importer, nodes, submaterial, palette, wear_alphas, principled, hal_shift=None):
    """Drive Base Color and F0; ``wear_alphas`` holds each base layer's ``blendAlpha`` (or None)."""
    if submaterial.shader_family != "LayerBlend_V2":
        return False
    indexed = {layer.name: layer for layer in submaterial.layer_manifest}
    base_layers = [indexed.get(f"BaseLayer{i}") for i in range(1, 5)]
    wear_layers = [indexed.get(f"WearLayer{i}") for i in range(1, 5)]
    alphas = list(wear_alphas) if wear_alphas is not None else [None] * 4
    pathless = {layer.name: layer for layer in getattr(submaterial, "pathless_layers", None) or ()}
    albedo_only = [False] * 4
    wear_albedo_only = [False] * 4
    # Only inside a four-layer stack: layer 4 starts it, and its Reflectance would be the engine's
    # unknown default, so a stack without a pathed layer 4 stays as before.
    stacked = base_layers[3] is not None
    for index in range(4):
        if wear_layers[index] is None and f"WearLayer{index + 1}" in pathless:
            wear_layers[index] = pathless[f"WearLayer{index + 1}"]
            wear_albedo_only[index] = True
        if index < 3 and stacked and base_layers[index] is None and f"BaseLayer{index + 1}" in pathless:
            base_layers[index] = pathless[f"BaseLayer{index + 1}"]
            albedo_only[index] = True
            if wear_alphas is not None and wear_layers[index] is not None:
                alphas[index] = _pathless_wear_alpha(importer, nodes, submaterial, base_layers[index], index)
    if base_layers[0] is not None and all(layer is None for layer in base_layers[1:]):
        # One layer and no blend map: the engine shades BaseLayer1 alone, by the same rules.
        albedo, reflectance = _worn_color(importer, nodes, base_layers[0], wear_layers[0], alphas[0], palette, -2200, hal_shift,
            wear_albedo_only[0])
    else:
        if base_layers[3] is None:
            return False
        mask = next((t for t in submaterial.texture_slots if t.role == "blend_mask" and t.export_path), None)
        if mask is None:
            return False
        image = importer._image_node(nodes, mask.export_path, x=-1800, y=-500, is_color=False)
        if image is None:
            return False
        image = importer._apply_uv_tiling(nodes, image.id_data.links, image,
            float(submaterial.public_params.get("BlendMapTiling", 1.0)), x=-2000, y=-500)
        separate = nodes.new("ShaderNodeSeparateColor")
        separate.mode = "RGB"
        separate.id_data.links.new(image.outputs[0], separate.inputs[0])
        albedo, reflectance = _blend_layers(importer, nodes, base_layers, separate.outputs, palette, -2200, hal_shift,
            wear_layers, alphas, albedo_only, wear_albedo_only)
    for name, value in (("Base Color", albedo), ("Metallic", 0.0), ("F0", reflectance), ("Use F0", 1.0)):
        _set_input(principled, name, value)
    return True
