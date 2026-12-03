"""These tests are skipped explicitly when the PyTorch/FM environment is missing."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HAS_RUNTIME = all(importlib.util.find_spec(name) is not None for name in ('torch', 'flow_matching'))


@unittest.skipUnless(HAS_RUNTIME, 'Requires PyTorch and official flow_matching; unavailable locally')
class RuntimeTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(2445)

    def test_official_path_endpoints_and_velocity(self):
        import torch
        from flow_matching.path import CondOTProbPath
        noise, target = torch.randn(2,3,16,16), torch.randn(2,3,16,16)
        path = CondOTProbPath().sample(x_0=noise, x_1=target, t=torch.tensor([0.,1.]))
        torch.testing.assert_close(path.x_t[0], noise[0])
        torch.testing.assert_close(path.x_t[1], target[1])
        torch.testing.assert_close(path.dx_t, target-noise)

    def test_model_gradients_and_condition_sensitivity(self):
        import torch
        from eq2445.model import ConditionalUNet
        model = ConditionalUNet(8)
        state, observed = torch.randn(2,3,16,16), torch.randn(2,3,16,16)
        output = model(state, torch.tensor([.2,.6]), observed, .2)
        self.assertEqual(output.shape, state.shape)
        output.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        changed = model(state, torch.tensor([.2,.6]), observed+1, .2)
        self.assertFalse(torch.allclose(output, changed))

    def test_official_solver_constant_field_and_nfe(self):
        import torch
        from eq2445.flow import reconstruct
        class Constant(torch.nn.Module):
            def forward(self, x, t, condition, sigma):
                return torch.ones_like(x)*2
        for method, nfe in [('euler',8), ('midpoint',16)]:
            result, measured = reconstruct(Constant(), torch.zeros(1,3,16,16), .2,
                                          torch.zeros(1,3,16,16), 8, method)
            torch.testing.assert_close(result, torch.ones_like(result)*2)
            self.assertEqual(measured, nfe)

    def test_tensor_psnr(self):
        import torch
        from eq2445.metrics import ImageMetrics
        metric = ImageMetrics('cpu', perceptual=False)
        image = torch.zeros(2,3,16,16)
        result = metric(image, image+.1)
        self.assertAlmostEqual(result['psnr'][0], 20., places=5)

    def test_batch_stream_restores_next_samples(self):
        import numpy as np
        import torch
        from eq2445.train import BatchStream
        data = [(np.array([i],dtype=np.float32), str(i)) for i in range(7)]
        stream = BatchStream(data, 4, 7)
        stream.next()
        checkpoint = stream.state_dict()
        expected = stream.next()
        restored = BatchStream(data, 4, 999)
        restored.load_state_dict(checkpoint)
        torch.testing.assert_close(expected, restored.next())

    def test_training_resume_matches_uninterrupted_cpu_run(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images, manifest = root/'images', root/'splits.json'
            environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            def run(*argv):
                result = subprocess.run([sys.executable, '-m', *argv], capture_output=True,
                                        text=True, env=environment, timeout=60)
                self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            run('scripts.make_smoke_data', '--out', str(images), '--count', '12')
            run('scripts.prepare_data', '--root', str(images), '--output', str(manifest))
            config = json.loads(Path('configs/smoke_cpu.json').read_text())
            config.update(data_root=str(images), manifest=str(manifest), max_seconds=120)
            config_path = root/'config.json'
            config_path.write_text(json.dumps(config))
            run('eq2445.train', '--config', str(config_path), '--out', str(root/'full'))
            config['max_steps'] = 2
            config_path.write_text(json.dumps(config))
            run('eq2445.train', '--config', str(config_path), '--out', str(root/'resumed'))
            config['max_steps'] = 3
            config_path.write_text(json.dumps(config))
            run('eq2445.train', '--config', str(config_path), '--out', str(root/'resumed'),
                '--resume', str(root/'resumed/latest.pt'))
            full = torch.load(root/'full/latest.pt', weights_only=True)
            resumed = torch.load(root/'resumed/latest.pt', weights_only=True)
            self.assertEqual(resumed['step'], 3)
            for name, value in full['model'].items():
                torch.testing.assert_close(value, resumed['model'][name], atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
