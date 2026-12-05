"""The colour space a texture is sampled in.

The exporter writes an ``sRGB`` chunk into a PNG whose DDS the engine reads through an sRGB
format, and ``gAMA`` 1.0 into one it reads linear (``tag_png_color_encoding``). That flag, not
the texture's role, decides what the shader sees: most LayerBlend_V2 blend masks are sRGB, so
the engine blends with the decoded weights, and some layer diffuse maps are linear.
"""
from __future__ import annotations


def png_color_encoding(path: str) -> bool | None:
    """True for an ``sRGB`` chunk after IHDR, False for ``gAMA`` 1.0, None when untagged."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(45)
    except OSError:
        return None
    if len(head) < 41 or head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    kind = head[37:41]
    if kind == b"sRGB":
        return True
    if kind == b"gAMA" and head[41:45] == (100_000).to_bytes(4, "big"):
        return False
    return None
