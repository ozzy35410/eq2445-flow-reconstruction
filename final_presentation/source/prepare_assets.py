"""Copies the example images the deck uses into final_presentation/assets (nearest-neighbour upscaled, no other processing)."""
import io
import os
import zipfile

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '../..'))
OUT = os.path.join(HERE, '../assets')
os.makedirs(OUT, exist_ok=True)
TEST = os.path.join(ROOT, 'server_files/final03_results/final03/jobs')
SIZE = 384


def save(image, name):
    image.convert('RGB').resize((SIZE, SIZE), Image.NEAREST).save(os.path.join(OUT, name+'.png'))


# Recon01 validation image 04 (church, reading A, 128 px)
z = zipfile.ZipFile(os.path.join(ROOT, 'server_files/recon01_results.zip'))
pre = 'recon01/jobs/grid_A_128/examples/04_n03028079_10133_'
for tag, name in (('x', 'recon_x'), ('midpoint_code_E128', 'recon_code'), ('midpoint_E128_D128', 'recon_good'),
                  ('euler_E4_D4', 'recon_bad'), ('euler_code_E4', 'recon_code_euler4')):
    save(Image.open(io.BytesIO(z.read(pre+tag+'.png'))), name)
# Test image (church, sigma = 0.2): original, noisy input, three methods, and Method 1 at several step counts
test = 'ILSVRC2012_val_00036229'
for job, suffix, name in (('test_m3_s2445', 'clean', 'test_clean'), ('test_m3_s2445', 'sigma_0.2_input', 'test_input'),
                          ('test_m3_s2445', 'sigma_0.2_direct', 'test_direct'), ('test_m1_s2445', 'sigma_0.2_e8_mean8', 'test_m1_mean8'),
                          ('test_m2j_s2445', 'sigma_0.2_e8_mean8', 'test_m2_mean8'), ('test_m1_s2445', 'sigma_0.2_e1_mean1', 'test_m1_e1'),
                          ('test_m1_s2445', 'sigma_0.2_e2_mean1', 'test_m1_e2'), ('test_m1_s2445', 'sigma_0.2_e8_mean1', 'test_m1_e8'),
                          ('test_m1_s2445', 'sigma_0.2_e32_mean1', 'test_m1_e32')):
    save(Image.open(os.path.join(TEST, job, 'examples', '%s_%s.png' % (test, suffix))), name)
# crops of the same test image (centre region, shown larger so that texture differences are visible)
for suffix, name in (('clean', 'crop_clean'), ('sigma_0.2_input', 'crop_input'), ('sigma_0.2_e1_mean1', 'crop_e1'), ('sigma_0.2_e2_mean1', 'crop_e2'),
                     ('sigma_0.2_e8_mean1', 'crop_e8'), ('sigma_0.2_e32_mean1', 'crop_e32')):
    job = 'test_m3_s2445' if suffix in ('clean', 'sigma_0.2_input') else 'test_m1_s2445'
    img = Image.open(os.path.join(TEST, job, 'examples', '%s_%s.png' % (test, suffix))).convert('RGB').crop((28, 26, 92, 90))
    img.resize((SIZE, SIZE), Image.NEAREST).save(os.path.join(OUT, name+'.png'))
# conditional reading C (Method 1, y = x + 0.2 eta), same validation image
preC = 'recon01/jobs/grid_C_m1_128/examples/04_n03028079_10133_'
for tag, name in (('y', 'c_y'), ('midpoint_code_E128', 'c_code')):
    save(Image.open(io.BytesIO(z.read(preC+tag+'.png'))), name)
# velocity error illustration (archived unconditional 64 px model, t = 0.5, one validation image)
import numpy as np  # noqa: E402
d = np.load(os.path.join(HERE, 'roundtrip_states.npz'))


def array(a, scale, name):
    v = np.clip((a/scale+1)/2, 0, 1)
    Image.fromarray((v.transpose(1, 2, 0)*255+.5).astype(np.uint8)).resize((SIZE, SIZE), Image.NEAREST).save(os.path.join(OUT, name+'.png'))


array(d['v_xt'], 1., 'v_xt'); array(d['v_target'], 2.5, 'v_target'); array(d['v_pred'], 2.5, 'v_pred')
array(d['v_pred']-d['v_target'], 2.5, 'v_error')
print('assets written to', os.path.abspath(OUT))
