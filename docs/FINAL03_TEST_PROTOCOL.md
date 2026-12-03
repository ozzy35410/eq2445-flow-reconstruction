# EQ2445 Final03: frozen test protocol

Frozen on 21 November 2026, before the reserved test split was ever loaded. Every choice below was made on the 200 validation images. The evidence is in `docs/FINAL02_ANALIZ.md`, mainly section 9.

The SHA-256 of this file is stored in the test plan and in every test summary. If the file changes, the run refuses to resume.

## 1. What is evaluated

- **Images:** the 200 reserved test images. They come from the official Imagenette *train* folder and were set aside at the start of the project. They are identity-disjoint from training, and the 12 nearest training/test pairs were checked by eye and are distinct photos.
- **Models:** the Final02 checkpoints at 30,000 updates, using the **EMA weights** (G2 decision). Before running, each checkpoint's SHA-256 must match the Final02 training record.
- **Core models (main table):** Method 1 (conditional FM from z), Method 2(j) (start at y + 0.1z) and the Direct U-Net. All are 128 px, with three training seeds: 2445, 2446 and 2447. That makes 9 models.
- **Supplementary models (single seed 2445, reported separately):** plain Method 2 (start exactly at y) at 128 px, and the three core methods at 256 px. That makes 4 models.
- **Code:** the measurement code is the unchanged Final02 `standard` evaluation, the same code that produced the validation numbers. Only the image split and the summary labels differ (`final03/evaluate.py`).
  - Noise levels: σ ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.4} at 128 px and σ ∈ {0, 0.1, 0.2, 0.4} at 256 px.
  - Samplers: Euler N ∈ {1, 2, 4, 8, 32} with 8 draws, averaged over K ∈ {1, 4, 8}. Method 2(j) is also run from a zero start, z0 with N ∈ {1, 2, 4}.
  - Precision: FP32 with TF32 disabled, and fixed per-image noise.
  - Metrics: PSNR, DISTS and LPIPS (AlexNet).

## 2. Pre-registered table rows (F1)

| Role | Direct | Method 1 | Method 2(j) |
|---|---|---|---|
| Point estimate (primary) | `direct` (1 NFE) | `e2_mean8`: Euler 2, mean of 8 (16 NFE) | `e2_mean8` (16 NFE) |
| Matched cost (1 NFE) | — | `e1_mean1` | `e1_mean1` |
| Cheap deterministic | — | — | `z0_e2` (2 NFE) |
| Sample | — | `e32_mean1`: Euler 32, one draw | `e32_mean1` |

Plain Method 2 is reported with `e1_mean1`. The 256 px models are reported with the same rows.

Every other variant is also measured and may be shown, but only as secondary results. It is never promoted to a main row after the test results are seen.

## 3. Metrics and uncertainty

- **Point estimates:** PSNR is primary, then DISTS and LPIPS.
- **Samples:** DISTS and LPIPS are primary; PSNR is also reported.
- **Across seeds:** the mean ± SD of the three per-seed dataset means.
- **Pre-registered contrasts:** for each seed, a paired bootstrap 95% interval over the 200 test images (4000 resamples). A contrast whose interval covers zero is reported as *inconclusive*.

## 4. Pre-registered contrasts and the validation values they test

Each difference is computed as b − a, using the same images and the same seed.

| # | Metric | b | a | Validation, σ = 0.2 (3 seeds) |
|---|---|---|---|---|
| 1 | PSNR | M2(j) `e2_mean8` | Direct | −0.21 / −0.20 / −0.19 dB |
| 2 | PSNR | M1 `e2_mean8` | Direct | −0.30 / −0.30 / −0.30 dB |
| 3 | LPIPS | M2(j) `e32_mean1` | Direct | −3.5 / −4.2 / −4.4 ×10⁻³ |
| 4 | DISTS | M2(j) `e32_mean1` | Direct | +5.4 / +5.6 / +4.8 ×10⁻³ |
| 5 | PSNR at σ = 0 (ordering) | — | — | Direct > M2(j) > M1 |

Each contrast is reported at every σ. σ = 0.2 is the headline value.

## 5. Rules

1. **The test split is scored once.** The first fresh start writes a marker file, and a second fresh start is refused. If the server stops, the run resumes. A job that was interrupted is recomputed with identical deterministic settings; that is the same measurement, not a new choice.
2. **Nothing changes after the results are seen:** no model, checkpoint, weight type, sampler, σ, row, metric or contrast. A finding that suggests a change is reported as a finding and applied only in future work.
3. **Everything is reported,** including results that contradict the validation predictions.
4. **Supplementary results stay separate.** Plain Method 2 and the 256 px rows are single-seed and are reported apart from the core table.
