import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from eq2445.data import ImageDataset, load_rgb, read_manifest
from eq2445.protocol import corrupt, integrate_reference, psnr, stable_seed


class ProtocolTests(unittest.TestCase):
    def test_psnr_known_value_and_identity(self):
        image = np.full((8, 8, 3), .5)
        self.assertAlmostEqual(psnr(image, image+.1), 20.)
        self.assertEqual(psnr(image, image), float('inf'))

    def test_psnr_rejects_bad_ranges_shapes_and_nan(self):
        for wrong in [np.ones((2,2,3))*2, np.zeros((2,3)), np.full((2,2,3), np.nan)]:
            with self.assertRaises(ValueError):
                psnr(np.zeros((2,2,3)), wrong)

    def test_observation_noise_is_unclipped_and_in_model_units(self):
        clean = np.ones((3, 8, 8))
        noise = np.ones_like(clean)
        observed = corrupt(clean, .2, noise)
        self.assertAlmostEqual(observed.max(), 1.2)
        self.assertAlmostEqual(((observed-clean)/2).mean(), .1)
        with self.assertRaises(ValueError):
            corrupt(clean, -.1, noise)

    def test_seeds_are_stable_and_separate_noise_sources(self):
        self.assertEqual(stable_seed('a', 'latent', 1), stable_seed('a', 'latent', 1))
        self.assertNotEqual(stable_seed('a', 'latent', 1), stable_seed('a', 'observation', 1))
        self.assertNotEqual(stable_seed('a', 'latent', 1), stable_seed('b', 'latent', 1))

    def test_ode_convergence_against_analytic_solution(self):
        exact = np.exp(-1)
        euler8 = abs(integrate_reference(lambda x,t: -x, [1.], 8)[0]-exact)
        euler32 = abs(integrate_reference(lambda x,t: -x, [1.], 32)[0]-exact)
        midpoint16 = abs(integrate_reference(lambda x,t: -x, [1.], 16, 'midpoint')[0]-exact)
        self.assertLess(euler32, euler8)
        self.assertLess(midpoint16, euler32)  # same NFE budget


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)/'images'
        self.root.mkdir()
        for i in range(12):
            Image.new('RGB', (24+i, 20), (i*17, 30, 120)).save(self.root/('%02d.png'%i))
        self.manifest = Path(self.temp.name)/'splits.json'
        subprocess.run([sys.executable, '-m', 'scripts.prepare_data', '--root', str(self.root),
                        '--output', str(self.manifest)], check=True, capture_output=True)

    def tearDown(self):
        self.temp.cleanup()

    def test_manifest_is_repeatable_and_splits_disjoint(self):
        other = Path(self.temp.name)/'again.json'
        subprocess.run([sys.executable, '-m', 'scripts.prepare_data', '--root', str(self.root),
                        '--output', str(other)], check=True, capture_output=True)
        self.assertEqual(self.manifest.read_bytes(), other.read_bytes())
        manifest = read_manifest(self.manifest)
        self.assertEqual({r['split'] for r in manifest['images']}, {'train','val','test'})

    def test_group_leakage_and_duplicate_content_are_rejected(self):
        original = json.loads(self.manifest.read_text())
        for failure in ['group', 'pixel_sha256']:
            manifest = json.loads(json.dumps(original))
            a = manifest['images'][0]
            b = next(r for r in manifest['images'] if r['split'] != a['split'])
            b[failure] = a[failure]
            self.manifest.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                read_manifest(self.manifest)

    def test_manifest_rejects_path_escape(self):
        manifest = json.loads(self.manifest.read_text())
        manifest['images'][0]['path'] = '../outside.png'
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            read_manifest(self.manifest)

    def test_changed_image_is_rejected_before_training(self):
        dataset = ImageDataset(self.root, self.manifest, 'train', 16)
        Image.new('RGB', (16,16), (1,2,3)).save(self.root/dataset.records[0]['path'])
        with self.assertRaises(ValueError):
            ImageDataset(self.root, self.manifest, 'train', 16)

    def test_preprocessing_rgb_shape_and_range(self):
        array = load_rgb(self.root/'00.png', 16)
        self.assertEqual(array.shape, (3,16,16))
        self.assertGreaterEqual(array.min(), -1.)
        self.assertLessEqual(array.max(), 1.)


if __name__ == '__main__':
    unittest.main()

