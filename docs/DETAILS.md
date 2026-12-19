# Details

Background for anyone who wants to go past the [README](../README.md): the result archives, what each folder holds and how
the original campaigns ran on the cluster. Run all commands from the repository root.

- [Reproduction notes](#reproduction-notes)
- [Result archives](#result-archives)
- [Repository layout](#repository-layout)
- [Running the original campaigns](#running-the-original-campaigns)
- [Not included](#not-included)

## Reproduction notes

`python -m scripts.reproduce --help` shows every option, and `list` prints the names of all jobs.

| Command | What it rebuilds |
|---|---|
| `run core` | The main table: 3 methods × 3 seeds, validation and test |
| `run all` | Everything in Final02 and Final03: also 256 px, half width, 2,000 images, solver and loss studies |
| `run train_m1_s2445 train_m2j_s2445 train_m1_256px_s2445`, then `recon` | Round trips and quantised codes (trains the unconditional model too) |

- The data split (12,994 training, 200 validation and 200 test images, with hashes) is in `manifests/`. Seeds, noise
  patterns and settings come from the same modules that ran on the cluster.
- Each trained model takes about 1 GB of disk, because several checkpoints are kept.
- Expect close but not identical numbers on another GPU or PyTorch version. On an RTX 3060 the first-update loss was
  0.15158 against 0.15160 on the cluster, and later updates drift apart through rounding.
- In code, Method 1 is `m1`, Method 2 is `m2j` (`m2` is the variant that starts exactly at `y`) and Method 3 is `m3` or
  `direct`.

## Result archives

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
| `scripts/` | `reproduce.py` (see the [README](../README.md#reproduce-the-results)), data preparation, environment checks, campaign launchers and analysis/plot scripts |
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
read the result archives from a local `server_files/` folder (see [Result archives](#result-archives)) and write tables,
figures and slides. The deck builder needs `python-pptx`:

```bash
python final_presentation/source/final_numbers.py          # -> final_numbers.json
python final_presentation/source/build_final.py EQ2445_Final.pptx
```

`roundtrip_states.npz` and the slide images are not included because they contain Imagenette photos.

## Not included

Datasets, the 128 and 256 px model checkpoints, example images, slide files with photos, and our internal working notes.
