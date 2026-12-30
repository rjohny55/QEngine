"""Regression check for the packaged SM75 attention patch. Runs without CUDA."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class GlimmerWarpArrival(unittest.TestCase):
    def test_arrival_after_warp_sync(self):
        here = Path(__file__).resolve().parent
        model = Path("src/models/glimmer")
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / model
            shutil.copytree(here.parents[1] / model, target)
            subprocess.run(
                ["git", "apply", str(here / "glimmer75.patch")], cwd=work, check=True
            )
            source = (target / "kernels/attention.cuh").read_text()
        for helper in ("bar_arrive_flat", "bar_arrive"):
            with self.subTest(helper=helper):
                body = source.split(f"DI void {helper}(unsigned at) {{", 1)[1].split("\n}", 1)[0]
                self.assertIn("qe::cuda_compat::barrier_arrive(at);", body)
                self.assertIn("__syncwarp();", body)
                self.assertLess(body.index("__syncwarp();"), body.index("if ("))


if __name__ == "__main__":
    unittest.main()
