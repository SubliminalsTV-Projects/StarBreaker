"""GlassPBR, as glassLib ``GlassShared`` and GlassPBR ``GlassPBR_PS`` compute it.

``GlassShared`` builds one glass layer and its transmittance:

    transmissive = MatDifColor.rgb, lerped to the palette's Glass colour by GlassTintStrength
                   (%USE_TINT_PALETTE, when the instance has a tint palette), times the TexSlot4
                   tint map (%TINT_MAP)
    Reflectance  = MatSpecColor.r;  Smoothness = MatSpecColor.a * TexSlot2 gloss (%NORMAL_MAP)
    IOR          = ReflectanceToIOR(MatSpecColor.r) = (1 + sqrt(F0)) / (1 - sqrt(F0))
    Reflectance  = saturate(Reflectance * ((thinFilm(NdotV * ThinFilmThickness) - 0.25) * ThinFilmStrength * 3 + 1))
                   (%THIN_FILM; ``thinfilm.dds`` sampled at (x, x), NdotV on the mapped normal)
    fresnel      = lerp(Reflectance.r, 1, (1 - NdotV_vertex)^5)
    ray          = RefractTIR(V, N, 1 / IOR);  path = Height / ray.z   (tangent space: z is the vertex normal)
    transmittance = exp(-(1 / max(transmissive, 0.01) - 1) * 0.1 * path)

and GlassPBR blends the pixel over what is behind it with a dual-source blend:

    glassOpacity = (1 - fresnel) * transmittance
    colour       = Specular * glassOpacity + Specular        opacity = 1 - glassOpacity
    final        = colour + background * glassOpacity

Without %REFRACTION or %SCREENSPACE_LIGHTING the background is not refracted: the blend sees it straight
through. So a Transparent BSDF tinted by ``glassOpacity`` plus a GGX Glossy BSDF tinted by
``F * (1 + glassOpacity)`` is the engine's blend term for term, with no absolute thickness: the engine's path
is in tangent-space units of height 1 (``Height`` is 1 unless %HEIGHT_MAP). The Glossy BSDF carries no Fresnel
of its own, so its colour takes Schlick's at the view angle; the engine's lights take theirs at the half
vector, which for a mirror-smooth visor is the same angle. The material is single-sided (no two-sided flag),
so its back faces are culled, as the rasteriser does.

Wear is ``Smoothness *= lerp(1, wearSmoothnessTexture, wearAmt)`` (``LayerAttribs_AddMicroSurface``), but
``wearSmoothnessTexture`` is TexSlot6, bound per object, and its default is not known, so the decoded
factor cannot be computed. :data:`GLASS_WEAR` stands in for it: smoothness is scaled by ``1 - GLASS_WEAR``.
Its 0.15 is a chosen value, not a decoded one.

Not ported: %DIRT, %CONDENSATION, %CRACKS, %DECAL, %EMISSIVE_MAP, %REFRACTION and fog.
"""

from __future__ import annotations

from typing import Any

from ..illum_utils import DEFAULT_SHININESS
from ..node_utils import _input_socket, _output_socket, _refresh_group_node_sockets
from ..record_utils import _authored_attribute_string, _authored_attribute_triplet, _resolve_public_param_default
from .node_math import NodeMath

# Written by the exporter (crate ``pipeline::textures::THIN_FILM_EXPORT``).
THIN_FILM_EXPORT_PATH = "Engine/EngineAssets/Textures/thinfilm.png"

FACING_GROUP = "StarBreaker Runtime GlassPBR Facing"
FACING_SIGNATURE = "glass_pbr_facing_v1"
GLASS_GROUP = "StarBreaker Runtime GlassPBR"
GLASS_SIGNATURE = "glass_pbr_v2"

# Smoothness lost to wear on every GlassPBR material: chosen, not decoded (TexSlot6's default is unknown).
GLASS_WEAR = 0.15

# glassLib defaults for params a material does not author.
_PARAM_DEFAULTS = {
    "glasstiling": 1.0,
    "glassvstretch": 1.0,
    "thinfilmthickness": 1.0,
    "thinfilmstrength": 1.0,
    "glasstintstrength": 1.0,
}


def _param(submaterial: Any, name: str) -> float:
    value = _resolve_public_param_default(submaterial, name)
    return float(value) if isinstance(value, float) else _PARAM_DEFAULTS[name]


def _slot_path(submaterial: Any, slot: str) -> str | None:
    texture = next((t for t in submaterial.texture_slots if t.slot == slot and t.export_path), None)
    return texture.export_path if texture is not None else None


def _gloss_path(submaterial: Any) -> str | None:
    """The TexSlot2 gloss (ddna alpha), exported as ``sqrt(1 - smoothness)``."""
    texture = next((t for t in submaterial.derived_textures
                    if t.derived_from_texture_identity == "ddna_normal" and t.derived_from_semantic == "smoothness"
                    and t.value_transform == "sqrt_one_minus" and t.export_path), None)
    return texture.export_path if texture is not None else None


def _normal_path(submaterial: Any) -> str | None:
    texture = next((t for t in submaterial.direct_textures
                    if t.role == "normal_gloss" and t.export_path), None)
    return texture.export_path if texture is not None else _slot_path(submaterial, "TexSlot2")


def build_glass_pbr_material(importer: Any, material: Any, submaterial: Any, palette: Any, plan: Any) -> None:
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    tokens = {token.upper() for token in submaterial.decoded_feature_flags.tokens}

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (900, 0)
    glass = nodes.new("ShaderNodeGroup")
    glass.node_tree = _ensure_glass_group(importer)
    _refresh_group_node_sockets(glass)
    glass.location = (600, 0)
    glass.label = "StarBreaker GlassPBR"
    facing = nodes.new("ShaderNodeGroup")
    facing.node_tree = _ensure_facing_group(importer)
    _refresh_group_node_sockets(facing)
    facing.location = (100, -300)
    facing.label = "StarBreaker GlassPBR Facing"

    def put(node: Any, name: str, value: Any) -> None:
        _input_socket(node, name).default_value = value

    # glassUV = baseUV * GlassTiling, v * GlassVStretch, in the engine's top-down v
    tiling = _param(submaterial, "glasstiling")
    v_tiling = tiling * _param(submaterial, "glassvstretch")
    coords = nodes.new("ShaderNodeTexCoord")
    coords.location = (-800, 0)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-600, 0)
    mapping.vector_type = "POINT"
    mapping.inputs["Scale"].default_value = (tiling, v_tiling, 1.0)
    mapping.inputs["Location"].default_value = (0.0, 1.0 - v_tiling, 0.0)
    links.new(coords.outputs["UV"], mapping.inputs["Vector"])

    def glass_texture(path: str | None, y: int, *, color: bool) -> Any:
        image = importer._image_node(nodes, path, x=-300, y=y, is_color=color) if path else None
        if image is not None:
            links.new(mapping.outputs["Vector"], image.inputs["Vector"])
        return image

    if "NORMAL_MAP" in tokens:
        normal = glass_texture(_normal_path(submaterial), -300, color=False)
        if normal is not None:
            links.new(normal.outputs["Color"], _input_socket(facing, "Normal Color"))
            put(facing, "Use Normal Map", 1.0)
        gloss = glass_texture(_gloss_path(submaterial), 0, color=False)
        if gloss is not None:
            links.new(gloss.outputs["Color"], _input_socket(glass, "Gloss"))
            put(glass, "Use Gloss Map", 1.0)
    if "TINT_MAP" in tokens:
        tint = glass_texture(_slot_path(submaterial, "TexSlot4"), 300, color=True)
        if tint is not None:
            links.new(tint.outputs["Color"], _input_socket(glass, "Tint Map"))
    if "HEIGHT_MAP" in tokens:
        height = glass_texture(_slot_path(submaterial, "TexSlot8"), 600, color=False)
        if height is not None:
            links.new(height.outputs["Color"], _input_socket(glass, "Height"))

    links.new(_output_socket(facing, "Normal"), _input_socket(glass, "Normal"))
    if "THIN_FILM" in tokens:
        put(facing, "Thin Film Thickness", _param(submaterial, "thinfilmthickness"))
        film = importer._image_node(nodes, THIN_FILM_EXPORT_PATH, x=350, y=-500, is_color=True)
        if film is not None:
            film.extension = "EXTEND"
            links.new(_output_socket(facing, "Thin Film UV"), film.inputs["Vector"])
            links.new(film.outputs["Color"], _input_socket(glass, "Thin Film"))
            put(glass, "Thin Film Strength", _param(submaterial, "thinfilmstrength"))

    diffuse = _authored_attribute_triplet(submaterial, "Diffuse") or (1.0, 1.0, 1.0)
    specular = _authored_attribute_triplet(submaterial, "Specular") or (0.0, 0.0, 0.0)
    shininess = _authored_attribute_string(submaterial, "Shininess")
    put(glass, "Transmissive", (*diffuse, 1.0))
    put(glass, "F0", specular[0])
    put(glass, "Smoothness", (float(shininess) if shininess else DEFAULT_SHININESS) / 255.0)
    put(glass, "Wear", GLASS_WEAR)
    if "USE_TINT_PALETTE" in tokens and palette is not None:
        links.new(importer._palette_color_socket(nodes, palette, "glass", x=350, y=300), _input_socket(glass, "Palette Glass"))
        put(glass, "Glass Tint Strength", _param(submaterial, "glasstintstrength"))
    two_sided = bool((submaterial.raw.get("alpha_config") or {}).get("two_sided"))
    put(glass, "Cull Back Faces", 0.0 if two_sided else 1.0)

    importer._wire_surface_shader_to_output(nodes, links, _output_socket(glass, "Shader"), output, plan, submaterial)
    importer._configure_material(material, blend_method=plan.blend_method, shadow_method=plan.shadow_method)


def _ensure_facing_group(importer: Any) -> Any:
    """The mapped normal and the thin-film lookup ``(x, x)``, ``x = NdotV * ThinFilmThickness``."""
    tree, group_in, group_out = importer._begin_runtime_shared_group(
        FACING_GROUP,
        signature=FACING_SIGNATURE,
        inputs=[("Normal Color", "NodeSocketColor"), ("Use Normal Map", "NodeSocketFloat"),
                ("Thin Film Thickness", "NodeSocketFloat")],
        outputs=[("Normal", "NodeSocketVector"), ("Thin Film UV", "NodeSocketVector")],
    )
    if tree.get("starbreaker_runtime_built_signature") == FACING_SIGNATURE:
        return tree
    nodes, links = tree.nodes, tree.links
    g = NodeMath(nodes, links)
    geometry = nodes.new("ShaderNodeNewGeometry")

    # UnpackNormalMap: x, y from the map, z rebuilt
    nx, ny, _ = g.split(_output_socket(group_in, "Normal Color"))
    nx = g.math("SUBTRACT", g.math("MULTIPLY", nx, 2.0), 1.0)
    ny = g.math("SUBTRACT", g.math("MULTIPLY", ny, 2.0), 1.0)
    nz = g.math("SQRT", g.math("MAXIMUM", g.math("SUBTRACT", 1.0, g.math("ADD", g.math("MULTIPLY", nx, nx),
                                                                                   g.math("MULTIPLY", ny, ny))), 0.0))
    encoded = g.join(*(g.math("ADD", g.math("MULTIPLY", c, 0.5), 0.5) for c in (nx, ny, nz)))
    normal_map = nodes.new("ShaderNodeNormalMap")
    links.new(encoded, _input_socket(normal_map, "Color"))
    normal = g.vlerp(_output_socket(geometry, "Normal"), _output_socket(normal_map, "Normal"),
                     _output_socket(group_in, "Use Normal Map"))
    normal = g.vec("NORMALIZE", normal)
    links.new(normal, group_out.inputs["Normal"])

    n_dot_v = g.math("MAXIMUM", g.math("MINIMUM", g.vec("DOT_PRODUCT", _output_socket(geometry, "Incoming"), normal), 1.0), 0.0)
    x = g.math("MULTIPLY", n_dot_v, _output_socket(group_in, "Thin Film Thickness"))
    # (x, x) in the engine's top-down v is (x, 1 - x) in Blender's
    links.new(g.join(x, g.math("SUBTRACT", 1.0, x), 0.0), group_out.inputs["Thin Film UV"])

    tree["starbreaker_runtime_built_signature"] = FACING_SIGNATURE
    return tree


def _ensure_glass_group(importer: Any) -> Any:
    """GlassShared's transmittance and GlassPBR's dual-source blend as Cycles closures."""
    tree, group_in, group_out = importer._begin_runtime_shared_group(
        GLASS_GROUP,
        signature=GLASS_SIGNATURE,
        inputs=[
            ("Normal", "NodeSocketVector"),
            ("Transmissive", "NodeSocketColor"),
            ("Palette Glass", "NodeSocketColor"),
            ("Glass Tint Strength", "NodeSocketFloat"),
            ("Tint Map", "NodeSocketColor"),
            ("F0", "NodeSocketFloat"),
            ("Smoothness", "NodeSocketFloat"),
            ("Gloss", "NodeSocketFloat"),
            ("Use Gloss Map", "NodeSocketFloat"),
            ("Wear", "NodeSocketFloat"),
            ("Thin Film", "NodeSocketColor"),
            ("Thin Film Strength", "NodeSocketFloat"),
            ("Height", "NodeSocketFloat"),
            ("Cull Back Faces", "NodeSocketFloat"),
        ],
        outputs=[("Shader", "NodeSocketShader")],
    )
    if tree.get("starbreaker_runtime_built_signature") == GLASS_SIGNATURE:
        return tree
    for name, value in (("Tint Map", (1.0, 1.0, 1.0, 1.0)), ("Height", 1.0), ("Thin Film", (0.25, 0.25, 0.25, 1.0)),
                        ("Transmissive", (1.0, 1.0, 1.0, 1.0)), ("Palette Glass", (1.0, 1.0, 1.0, 1.0))):
        tree.interface.items_tree[name].default_value = value
    nodes, links = tree.nodes, tree.links
    g = NodeMath(nodes, links)
    inp = lambda name: _output_socket(group_in, name)  # noqa: E731
    geometry = nodes.new("ShaderNodeNewGeometry")
    view, vertex_normal, normal = _output_socket(geometry, "Incoming"), _output_socket(geometry, "Normal"), inp("Normal")

    def saturate(value: Any) -> Any:
        return g.math("MAXIMUM", g.math("MINIMUM", value, 1.0), 0.0)

    def per_channel(op: str, value: Any, operand: float | None = None) -> Any:
        return g.join(*(g.math(op, c) if operand is None else g.math(op, c, operand) for c in g.split(value)))

    def schlick(n_dot_v: Any) -> Any:
        return g.math("POWER", g.math("SUBTRACT", 1.0, n_dot_v), 5.0)

    # smoothness = MatSpecColor.a * gloss; the gloss map holds sqrt(1 - gloss)
    gloss_map = g.math("SUBTRACT", 1.0, g.math("MULTIPLY", inp("Gloss"), inp("Gloss")))
    smoothness = g.math("MULTIPLY", inp("Smoothness"), g.lerp(1.0, gloss_map, inp("Use Gloss Map")), clamp=True)
    smoothness = g.math("MULTIPLY", smoothness, g.math("SUBTRACT", 1.0, inp("Wear")), clamp=True)
    roughness = g.math("SUBTRACT", 1.0, smoothness, clamp=True)  # GGX alpha (1 - s)^2; Blender squares roughness

    root = g.math("SQRT", inp("F0"))
    ior = g.math("DIVIDE", g.math("ADD", 1.0, root), g.math("SUBTRACT", 1.0, root))

    # thin film: Reflectance = saturate(F0 * ((T - 0.25) * strength * 3 + 1))
    film = g.scale(g.vec("SUBTRACT", inp("Thin Film"), (0.25, 0.25, 0.25)), g.math("MULTIPLY", inp("Thin Film Strength"), 3.0))
    reflectance = g.saturate3(g.scale(g.vec("ADD", film, (1.0, 1.0, 1.0)), inp("F0")))

    n_dot_v = saturate(g.vec("DOT_PRODUCT", view, normal))
    vertex_n_dot_v = saturate(g.vec("DOT_PRODUCT", view, vertex_normal))
    fresnel = g.lerp(g.split(reflectance)[0], 1.0, schlick(vertex_n_dot_v))

    # transmittance along RefractTIR(V, N, 1 / IOR), measured against the vertex normal
    refracted = g.scale(g.vec("SUBTRACT", view, g.scale(normal, g.vec("DOT_PRODUCT", view, normal))),
                        g.math("DIVIDE", 1.0, ior))
    sin2 = g.vec("DOT_PRODUCT", refracted, refracted)
    ray = g.vec("ADD", refracted, g.scale(normal, g.math("SQRT", g.math("MAXIMUM", g.math("SUBTRACT", 1.0, sin2), 0.0))))
    path = g.math("DIVIDE", inp("Height"), g.math("MAXIMUM", g.vec("DOT_PRODUCT", ray, vertex_normal), 0.0001))
    transmissive = g.vec("MULTIPLY", g.vlerp(inp("Transmissive"), inp("Palette Glass"), inp("Glass Tint Strength")),
                         inp("Tint Map"))
    density = g.scale(g.vec("SUBTRACT", g.vec("DIVIDE", (1.0, 1.0, 1.0), g.vec("MAXIMUM", transmissive, (0.01, 0.01, 0.01))),
                                (1.0, 1.0, 1.0)), 0.1)
    transmittance = per_channel("EXPONENT", g.scale(density, g.math("MULTIPLY", path, -1.0)))
    glass_opacity = g.scale(transmittance, g.math("SUBTRACT", 1.0, fresnel))

    # specular counted (1 + glassOpacity) times; F at the view angle on the mapped normal
    view_fresnel = g.vlerp(reflectance, (1.0, 1.0, 1.0), schlick(n_dot_v))
    specular = g.vec("MULTIPLY", view_fresnel, g.vec("ADD", glass_opacity, (1.0, 1.0, 1.0)))
    glossy = nodes.new("ShaderNodeBsdfGlossy")
    glossy.distribution = "GGX"
    links.new(specular, _input_socket(glossy, "Color"))
    links.new(roughness, _input_socket(glossy, "Roughness"))
    links.new(normal, _input_socket(glossy, "Normal"))
    behind = nodes.new("ShaderNodeBsdfTransparent")
    links.new(glass_opacity, _input_socket(behind, "Color"))
    blend = nodes.new("ShaderNodeAddShader")
    links.new(behind.outputs[0], blend.inputs[0])
    links.new(glossy.outputs[0], blend.inputs[1])

    # culled back faces and clip(height - 0.01) leave nothing drawn
    culled = g.math("MULTIPLY", _output_socket(geometry, "Backfacing"), inp("Cull Back Faces"))
    clipped = g.math("LESS_THAN", inp("Height"), 0.01)
    nothing = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    links.new(g.math("MAXIMUM", culled, clipped), mix.inputs[0])
    links.new(blend.outputs[0], mix.inputs[1])
    links.new(nothing.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], group_out.inputs["Shader"])

    tree["starbreaker_runtime_built_signature"] = GLASS_SIGNATURE
    return tree
