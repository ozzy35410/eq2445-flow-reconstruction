# Image reconstruction with flow matching

How closely can flow matching recover a photograph from a noisy copy? We trained two flow-matching models and a direct
U-Net on the same data and compared how close each one gets to the original.

KTH EQ2445 project, autumn 2026 · Naicheng Jiang and Oğuzhan Oğuz · Supervisor: Prof. Markus Flierl

**[See the images and the final report on the project page →](https://oguzhanoguz.vercel.app/projects/image-generation-using-flow-matching)**

## Methods

The input is `y = x + σ·η`: a clean photo `x` plus Gaussian noise. All three methods use the same U-Net and the same
training photos from [Imagenette](https://github.com/fastai/imagenette) at 128 × 128 px.

| | Method | Starts from |
|---|---|---|
| **M1** | Conditional flow matching | Gaussian noise |
| **M2** | Image-to-image flow | `y` plus a little extra noise |
| **M3** | Direct U-Net | `y`, with a single network call |

## Results

200 test photos at σ = 0.2, mean of three trainings:

| Output | Network calls | PSNR ↑ | LPIPS ↓ | DISTS ↓ |
|---|---:|---:|---:|---:|
| Noisy input | – | 20.52 | 0.277 | 0.290 |
| **M3**, direct U-Net | 1 | **30.94** | 0.043 | **0.116** |
| **M2**, average of 8 samples | 16 | 30.75 | 0.053 | 0.135 |
| **M1**, average of 8 samples | 16 | 30.64 | 0.047 | 0.122 |
| **M2**, one 32-step sample | 32 | 28.14 | **0.040** | 0.121 |
| **M1**, one 32-step sample | 32 | 28.36 | 0.042 | 0.128 |

- **The direct U-Net had the highest PSNR** at every noise level we tested.
- **More flow steps add detail but lower PSNR**, because each sample places the details differently.
- **With the original available, a flow can encode and decode it:** 72 of 100 photos came back identical at 8 bits.

## Reproduce the results

You need Python 3.11 and a CUDA GPU. The data takes about 1 GB of disk. Training one model takes about 1 hour on an H100
slice, or about 3 hours on an RTX 3060 laptop GPU.

```bash
git clone https://github.com/ozzy35410/eq2445-flow-reconstruction.git
cd eq2445-flow-reconstruction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-cluster.txt

python -m scripts.reproduce data                 # download and check the photos
python -m scripts.reproduce run test_m3_s2445    # train one direct U-Net and test it
python -m scripts.reproduce compare              # your numbers next to ours
```

`run core` trains all nine models of the table. Every command can be started again after an interruption.

To check the setup first, `run --smoke eval_m3_s2445_ema` goes through the whole chain in a few minutes, and
`python -m unittest discover -s tests` runs the tests without a GPU.

## Where things are

| Path | Contents |
|---|---|
| `scripts/reproduce.py` | The script above |
| `eq2445/`, `final01/` | Data loading, U-Net, flow matching, metrics |
| `final02/`, `final03/` | Final training and the test evaluation |
| `recon01/` | Round trips and quantised codes |
| `report/` | Analysis and numbers behind the final report |
| `manifests/` | The exact data split |

Everything else is in **[docs/DETAILS.md](docs/DETAILS.md)**: the full folder list, the
[result archives](https://github.com/ozzy35410/eq2445-flow-reconstruction/releases/tag/final-results), the earlier
experiments and the original cluster runs. Libraries and dataset are credited in [THIRD_PARTY.md](THIRD_PARTY.md).
