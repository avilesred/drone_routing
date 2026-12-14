import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as cli                                       # noqa: E402
from scripts.generate_instances import generate          # noqa: E402


class TestCLI(unittest.TestCase):
    def test_runs_on_arbitrary_json_instance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mi_instancia.json")
            with open(path, "w") as fh:
                json.dump(generate(6, 3, 3, seed=3, name="mi_instancia"), fh)
            out = os.path.join(tmp, "out")
            cli.main(["--instance", path, "--algo", "all", "--time-limit", "10", "--out", out, "--plot"])
            names = os.listdir(out)
            for algo in ("exact_bb", "geo_heuristic", "metaheuristic"):
                self.assertIn(f"mi_instancia_{algo}_front.csv", names)
                self.assertIn(f"mi_instancia_{algo}_min_dist.png", names)


if __name__ == "__main__":
    unittest.main()
