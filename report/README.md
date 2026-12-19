# Numbers behind the final report

| File | What it does |
|---|---|
| `analyse.py` | Recomputes the report's statistics from the five result archives and the 64 px pilots in the release |
| `figures.py` | Draws the data figures (2, 3, 4, 7, 8 and 9) as PDF into `figures/` |
| `numbers/` | The CSV and JSON files written by `analyse.py` and used in the report |

```bash
python report/analyse.py      # about 15 seconds, needs the archives in server_files/ (see [docs/DETAILS.md](../docs/DETAILS.md#result-archives))
python report/figures.py      # needs only numbers/ and `pip install reportlab`
```

`analyse.py` checks the archives while it reads them: the split sizes, the recorded file hashes, every mean against the
stored summary, and PSNR against MSE. No model is loaded.

| Report section | Files in `numbers/` |
|---|---|
| II, Gaussian example | `gaussian.csv` |
| III, pilots and training cost | `pilots.csv`, `training.csv`, `ema.csv`, `summary.json` |
| IV, round trips | `roundtrip.csv`, `asymmetry.csv`, `controls.csv` |
| V, denoising | `core.csv`, `all_scores.csv`, `contrasts.csv`, `agreement.csv`, `supplementary.csv` |
| VI, solver steps | `decomposition.csv` |
| VII, quantisation | `quantization.csv`, `independent256.csv`, `fixed_code.csv`, `factorial.csv` |
| VIII, loss and quality | `field.csv`, `calibration.csv` |
