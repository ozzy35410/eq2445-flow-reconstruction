import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class AnalysisTests(unittest.TestCase):
    def test_paired_summary_uses_model_minus_input_and_renders_plot(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'summary.json').write_text(json.dumps(dict(
                checkpoint_sha256='synthetic_test_fixture', split='val', checkpoint_step=0)))
            with (root/'per_image.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['image', 'sigma', 'psnr', 'input_psnr', 'dists', 'input_dists'])
                writer.writeheader()
                for sigma in [.1, .2]:
                    for i in range(4):
                        writer.writerow(dict(image=str(i), sigma=sigma, psnr=21+i,
                                             input_psnr=20+i, dists=.2, input_dists=.3))
            subprocess.run([sys.executable, '-m', 'scripts.summarize', '--evaluation', str(root)],
                           check=True, capture_output=True, timeout=30,
                           env=dict(os.environ, MPLCONFIGDIR=str(root/'mpl')))
            result = json.loads((root/'paired_differences.json').read_text())
            for row in result['results']:
                expected = 1.0 if row['metric']=='psnr' else -.1
                self.assertAlmostEqual(row['model_minus_input'], expected)
                self.assertAlmostEqual(row['ci95'][0], expected)
                self.assertAlmostEqual(row['ci95'][1], expected)
            self.assertGreater((root/'quality_vs_noise.png').stat().st_size, 1000)


if __name__ == '__main__':
    unittest.main()
