# EQ2445 · Image reconstruction with flow matching

Code for the KTH EQ2445 project *Image Generation using Flow Matching and Original Images*
(autumn 2026).

**Team:** Naicheng Jiang and Oğuzhan Oğuz · **Supervisor:** Prof. Markus Flierl

We take a clean photo `x`, add Gaussian noise (`y = x + σ·η`, σ from 0 to 0.4) and ask how close
three methods bring the output back to `x`:

| | Method 1 · Conditional FM | Method 2 · Image-to-image translation | Method 3 · Direct U-Net |
|---|---|---|---|
| Starts from | noise `z ~ N(0, I)` | `y + 0.1·z` | no flow |
| NFE (U-Net calls) | N Euler steps | N Euler steps | 1 |
| New draw for the same `y` | new sample | new sample | same output |
| Code name | `m1` | `m2j` (plain Method 2, start at `y`: `m2`) | `m3` / `direct` |

All three use the same U-Net (64 base channels), 128 × 128 px images, 30,000 updates, EMA weights
and three training seeds (2445, 2446, 2447). Data: [Imagenette](https://github.com/fastai/imagenette)
(10 classes), 12,994 training images, plus 200 validation and 200 test images held out from the
official training folder. Metrics: PSNR, DISTS and LPIPS (AlexNet).

The flow-matching path and ODE solvers come from Meta's
[`flow_matching`](https://github.com/facebookresearch/flow_matching) library. The U-Net, training
loop, evaluation and experiment controllers are our own code.

## Main findings

- **Which method is closest to `x`?** Direct U-Net. At σ = 0.2 it reaches 30.94 dB in one network call; the best flow
  result is 30.75 dB (Method 2, 8 draws × 2 Euler steps = 16 calls). It also has the highest PSNR at every other noise
  level we tested (test set, mean of 3 seeds).
- **RQ1 · How should "close" be measured?** No single answer: LPIPS prefers a 32-step flow sample, DISTS prefers
  Direct U-Net (σ ≥ 0.2).
- **RQ2 · Input noise:** the gain over `y` grows from 6.1 to 12.4 dB (σ = 0.05 → 0.4), but the output gets less accurate.
- **RQ3 · Velocity field:** a lower CFM loss goes with a higher PSNR (rank correlation −0.99 over 21 weight settings
  from 5 trainings).
- **Euler steps:** more steps mainly add spread between draws; the error of their mean hardly changes. One 32-step
  sample has 1.8 to 1.9 times the MSE of Direct U-Net, and an accurate solver 2.0 times, the factor expected for a single
  draw from the posterior (validation set).
- **Round trip (image → FM code → image):** with 128 midpoint steps each way, 72 of 100 images come back identical in
  8 bits, with a mean MSE of 6.6×10⁻⁷. With Euler it is 1.4×10⁻². The coarser of the two sides sets the error.
- **Quantised codes:** at 6 bits per value the flow code reconstructs better than the residual `x − y` or the image
  itself at every positive noise level. At 4 bits the best choice depends on σ.

The test split was scored once, with a protocol frozen beforehand on validation data:
[docs/FINAL03_TEST_PROTOCOL.md](docs/FINAL03_TEST_PROTOCOL.md).

## Reproduce the results

You need Python 3.11 (3.10+ for the pinned versions), a CUDA GPU, about 1 GB of disk for the data and 1 GB for each
trained model. Training one 128 px model takes about 1.1 hours and 1.4 GB of GPU memory on a KTH H100 slice,
or about 3 hours on an RTX 3060 laptop GPU.

```bash
git clone https://github.com/ozzy35410/eq2445-flow-reconstruction.git
cd eq2445-flow-reconstruction
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-cluster.txt    # the versions of the final runs; requirements.txt is looser

python -m scripts.reproduce data                     # downloads Imagenette and checks all 13,394 images
python -m scripts.reproduce run --smoke eval_m3_s2445_ema   # a few minutes: 6 updates, 8 validation images
python -m scripts.reproduce run test_m3_s2445        # trains Direct U-Net (seed 2445), then scores the test images
python -m scripts.reproduce compare                  # your PSNR, LPIPS and DISTS next to ours
```

| Command | What it rebuilds |
|---|---|
| `run core` | The main table: 3 methods × 3 seeds, validation and test |
| `run all` | Everything in Final02 and Final03: also 256 px, half width, 2,000 images, solver and loss studies |
| `run train_m1_s2445 train_m2j_s2445 train_m1_256px_s2445`, then `recon` | Round trips and quantised codes (trains the unconditional model too) |
| `list` | The names of all jobs |

Start a command again after an interruption: finished jobs are skipped and training continues from its last checkpoint.
The data split (12,994 training, 200 validation, 200 test images, with hashes) is in `manifests/`, and the seeds, noise
patterns and settings come from the same modules that ran on the cluster. Expect close but not identical numbers on
another GPU or PyTorch version. On the RTX 3060 the first-update loss was 0.15158 against 0.15160 on the cluster, and
later updates drift apart through rounding.

The trained weights are not published, so reproducing a table means training again. All our measurements are in the
release, so the tables and figures can be rebuilt without a GPU:

## Results

The result archives are attached to the release
[final-results](https://github.com/ozzy35410/eq2445-flow-reconstruction/releases/tag/final-results):

| File | Contents | Split |
|---|---|---|
| `final01_results.zip` | Final01: G1 timing pilots, Euler deep dive, noise-free ceilings, field error | validation |
| `final02_results.zip` | Final02: training logs and validation grids of the final models | validation |
| `final03_results.zip` | Final03: the one-time test evaluation | test |
| `recon01_results.zip` | Perfect-reconstruction experiment | validation |
| `d5_256px_results.zip` | 256 px Method 1 models and D5 code experiments (64/256 px), with their scripts and notes | validation |
| `pilots64_results.zip` | The 64 px pilot runs quoted in the report | validation |
| `unconditional64_s2445_10k.pt` | Weights of the small 64 px model used in the round-trip checks (`recon` downloads it) | |
| `SHA256SUMS` | Checksums of the files above | |

They hold the numbers only: per-image metrics (`per_image.csv`), summaries, configs, data manifests,
training logs and console logs. The example images (PNG) and the FM code arrays (NPZ) were removed because
they show Imagenette photos; `bundle_manifest.json` still lists them. The same applies to the 256 px / D5
package, whose README describes its contents.

To run the analysis scripts, put the archives in `server_files/` at the repository root:

```bash
mkdir -p server_files && cd server_files
# download the zips and SHA256SUMS from the release into this folder, then:
sha256sum -c SHA256SUMS
for s in final01 final02 final03; do unzip -q ${s}_results.zip -d ${s}_results; done
cd ..   # the recon01, d5_256px and pilots64 archives are read as zip files; leave them as they are
python report/analyse.py                               # every number in the final report -> report/numbers/
python report/figures.py                               # its data figures -> report/figures/ (needs reportlab)
python docs/research_assets/final03/test_table.py      # test table
python docs/research_assets/final03/contrasts.py       # pre-registered contrasts
python meeting_1124/source/slide_numbers.py            # numbers used on the slides
```

With these archives in place, `final_presentation/source/final_numbers.py` reproduces `final_numbers.json`
exactly, apart from the recorded hash of the smaller `recon01_results.zip`.

## Repository layout

| Path | What it is |
|---|---|
| `eq2445/` | Core package: data loading, U-Net, flow-matching training, metrics, evaluation |
| `final01/` | Final01 campaign: full training pool, resolution/time budget (G1), Euler and loss diagnostics |
| `final02/` | Final02 campaign: final 128 px models (3 methods × 3 seeds, EMA), 256 px check, validation grids |
| `final03/` | Final03: one-time test-split evaluation of the Final02 models (frozen protocol) |
| `recon01/` | Perfect-reconstruction experiment: FM encoder/decoder round trip, step counts, solvers, FM code images |
| `research/`, `followup04/`–`followup06/` | Earlier campaigns (before the 16 November midterm); the final campaigns import from them |
| `scripts/` | `reproduce.py` (see above), data preparation, environment checks, campaign launchers and analysis/plot scripts |
| `manifests/` | The recorded data splits: every image with its split and hash |
| `report/` | Analysis and figures of the final report, with the resulting numbers |
| `tests/` | Unit and end-to-end tests (CPU, synthetic data) |
| `configs/` | Small training configs for smoke tests and pilots |
| `docs/research_assets/` | Analysis scripts for Final01–03 and analytic figures |
| `final_presentation/source/` | Builder for the final slide deck, plus the numbers it uses (`final_numbers.json`) |
| `meeting_1124/source/` | Numbers for the 24 November results slides (`slide_numbers.py`), also read by the final deck |
| `FINAL0?_UPDATE_MANIFEST.json` | File hashes each final campaign checks before it starts |

### Which code produced which experiment in the final talk

| Experiment | Question | Code | Data split |
|---|---|---|---|
| 1 | Which method, effect of noise (RQ2), choice of metric (RQ1) | `final02` (training), `final03` (test) | test |
| 2 | Do more Euler steps help? | `final02` validation grids, `final01` diagnostics | validation |
| 3 | Perfect reconstruction | `recon01` | validation |
| 4 | FM code image at low precision | `recon01` (128 px)¹ | validation |
| 5 | Velocity-field error vs PSNR (RQ3) | `final02` loss jobs | validation |

¹ The 256 px row of Experiment 4 and the backup slide come from a separately trained 256 px model. Its scripts
and results are in `d5_256px_results.zip` in the release, not in this repository's code.

## Running the original campaigns

### Environment

Python 3.9+ (the cluster used 3.11) and a PyTorch/torchvision pair that matches your CUDA driver. `requirements-cluster.txt`
lists the exact versions of the final runs. For another CUDA version, install PyTorch first and then:

```bash
python -m pip install -r requirements.txt
python -m scripts.preflight --output runs/preflight.json   # checks CUDA, metrics and pretrained weights
```

`scripts/setup_env.sh` creates a virtual environment with a pinned PyTorch pair (`cpu`, `cu121`, `cu124`
or `existing`).

### Tests

```bash
python -m unittest discover -s tests
```

The tests run on CPU with synthetic images; no data or GPU needed. The GitHub workflow
(`.github/workflows/tests.yml`) runs them with a short synthetic training and evaluation:

```bash
python -m scripts.run_pilot --smoke --out runs/smoke01
```

### The final campaigns

The campaigns ran one after another on a KTH H100 (MIG 1g.20gb). Each controller is sequential and resumable,
writes a status file and refreshes a result ZIP after every job:

```bash
bash scripts/run_final01.sh --out runs/final01            # reads runs/followup05 (--previous)
bash scripts/run_final02.sh --out runs/final02            # reads runs/final01 (--previous)
python -m scripts.final02_resume --out runs/final02 --resume   # resume Final02 after a server stop
python -m final03.campaign --out runs/final03             # test split: a second fresh start is refused
python -m recon01.run --out runs/recon01
```

Each campaign reads the outputs of the previous one (data manifests, checkpoints and their hashes), which are
not in this repository. These controllers therefore record exactly what was run; from a fresh clone, use
`scripts.reproduce` instead. `--dry-run` prints a campaign's plan without running it.

Notes:

- `final02.campaign --resume` has a bug: it compares a JSON-loaded plan with a freshly built one, so the
  comparison never matches. `scripts/final02_resume.py` works around it without changing `final02/`.
- `recon01` needs the archived 64 px unconditional model in `recon01/assets/`. It is attached to the release, and
  `python -m scripts.reproduce recon` downloads it. Run directly, `recon01.run` accepts only the original cluster
  checkpoints.
- The cluster versions of `FINAL0?_UPDATE_MANIFEST.json` also listed our internal planning notes, which are not
  published. Those entries were removed here; every code file listed still has the hash that ran on the cluster.
- After the run, the console messages in `recon01/run.py` were translated to English and one docstring in
  `recon01/jobs.py` was reworded. The run used
  implementation hash `bcecdf4134952a1feddd0d7050663018b800856af28369079b80a48004011a02`, so a run folder made
  with the original code will be recomputed, not skipped, by this version.

### Analysis and slides

The scripts in `docs/research_assets/final0?/`, `final_presentation/source/` and `meeting_1124/source/`
read the result archives from a local `server_files/` folder (see [Results](#results)) and write tables,
figures and slides. The deck builder needs `python-pptx`:

```bash
python final_presentation/source/final_numbers.py          # -> final_numbers.json
python final_presentation/source/build_final.py EQ2445_Final.pptx
```

`roundtrip_states.npz` and the slide images are not included because they contain Imagenette photos.

## Not included

Datasets, the 128 and 256 px model checkpoints, example images, slide files with photos, and our internal working notes.
The result archives are in the release, not in the git history.
See [THIRD_PARTY.md](THIRD_PARTY.md) for the libraries, metrics and dataset we use.
