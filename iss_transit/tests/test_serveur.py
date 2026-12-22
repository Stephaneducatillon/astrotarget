"""python -m unittest discover tests"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import serveur

L1 = "1 25544U 98067A   14020.93268519  .00009878  00000-0  18200-3 0  5082"
L2 = "2 25544  51.6498 109.4756 0003572  55.9686 274.8005 15.49815350868473"


class TestTle(unittest.TestCase):
    def test_formats(self):
        for text in (f"ISS (ZARYA)   \r\n{L1}\r\n{L2}\r\n", json.dumps({"name": "ISS (ZARYA)", "line1": L1, "line2": L2})):
            self.assertEqual(serveur.parse_tle(text, 25544), {"name": "ISS (ZARYA)", "line1": L1, "line2": L2})

    def test_refus(self):
        for text, norad in (("No GP data found", 25544), (f"X\n{L1}\n{L2}", 20580), (f"X\n{L1[:-1]}3\n{L2}", 25544)):
            with self.assertRaises(ValueError):
                serveur.parse_tle(text, norad)

    def test_cache_hors_ligne(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(serveur, "CACHE", Path(d)), \
                mock.patch("urllib.request.urlopen", side_effect=OSError("hors ligne")):
            with self.assertRaises(RuntimeError):
                serveur.get_tle(25544)
            old = {"name": "ISS", "line1": L1, "line2": L2, "fetched": time.time() - 86400}
            (Path(d) / "25544.json").write_text(json.dumps(old))
            self.assertTrue(serveur.get_tle(25544)["stale"])


if __name__ == "__main__":
    unittest.main()
