import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

SOURCE = Path(__file__).resolve().parents[1] / "starbreaker_addon/runtime/importer/texture_color_space.py"
spec = importlib.util.spec_from_file_location("texture_color_space", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _png(*chunks):
    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    return b"\x89PNG\r\n\x1a\n" + ihdr + b"".join(chunks) + _chunk(b"IEND", b"")


class PngColorEncodingTests(unittest.TestCase):
    def _encoding(self, data):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "texture.png"
            path.write_bytes(data)
            return module.png_color_encoding(str(path))

    def test_srgb_chunk_is_srgb(self):
        self.assertIs(self._encoding(_png(_chunk(b"sRGB", b"\x00"))), True)

    def test_unit_gamma_is_linear(self):
        self.assertIs(self._encoding(_png(_chunk(b"gAMA", struct.pack(">I", 100_000)))), False)

    def test_other_gamma_is_untagged(self):
        self.assertIsNone(self._encoding(_png(_chunk(b"gAMA", struct.pack(">I", 45_455)))))

    def test_untagged_or_missing_is_none(self):
        self.assertIsNone(self._encoding(_png()))
        self.assertIsNone(self._encoding(b"not a png"))
        self.assertIsNone(module.png_color_encoding(str(Path(tempfile.gettempdir()) / "no-such-texture.png")))


if __name__ == "__main__":
    unittest.main()
