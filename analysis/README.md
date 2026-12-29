# Reproducing the Group 14 final report

From the ML_BIRD repository root, use Python 3.11 and NumPy 1.25.2.

```sh
python -m pip install numpy==1.25.2
python analysis/replay_supplement.py --full
```

The command writes tables and logs to a new directory and prints its location. To choose a location, append `--out run/paper-replay` with a directory that does not exist yet. The run uses local files only. Omit `--full` to skip the original [V2 replay](../v2/replay.py).

## What the command recomputes

| Input in this checkout | Calculation |
| --- | --- |
| [V2 features and classifier weights](../v2/frozen/) | Under `--full`, recompute 201,744 predictions and verify the V2 snapshot and 28,811 masks. |
| [Eight pilot birds](../results/review/pilot_features.npz) | Compare the 576 decisions from a second encoding of 24 views against the original predictions. |
| [Validation scores](../results/review/validation_logits.npz) | Search all 231 blends per encoder on 1,729 validation photos, then evaluate the selected weights on stored test features. |
| [Training controls](review_controls.py) and [test predictions](../v2/results/) | Compare fixed and adaptive weighting, count errors matching the donor species and compute per-species and paired results. |
| [Photographer analysis](authorstudy/) | Compare the credit groups with equal weights per photo and per species. |
| [Grayscale and resolution predictions](../results/interventions.npz) | Recompute the tables from 806,976 saved class predictions, including paired changes and bird area groups. |
| [Background RGB sums](../results/color/donor_rgb_sums.npz) | Estimate 20 training prototypes and evaluate them on 350 held-out backgrounds. |
| [Color and texture predictions](../results/color/color_predictions.npz) | Recompute statistics for 1,210,464 saved predictions covering channel removal, hue rotation, pixel shuffling and species tints. |

The check compares 22 generated CSV files with the published tables. The logs include the V1/V2 split comparison, corrections and losses, blur and background-only tests, group minima and uncertainty estimates. The two large intervention counts refer to saved predictions. The offline command does not need the source images or run the encoders again.

For the four tables produced by `review_controls.py` alone, use `python analysis/review_controls.py . run/controls`. The dot is the repository root. The program writes to the second argument.

## Optional image inference

These commands use the [frozen manifests and masks](../v2/frozen/) and the [recorded encoder revisions](../config/experiment.json). The original photographs, pretrained encoders and CUDA installation are external inputs. We used Python 3.11, Pillow 11.0.0, NumPy 1.25.2, OpenCV 4.11.0, PyTorch 2.11.0 with CUDA 12.6 and torchvision 0.26.0. Install the dependencies in [requirements.txt](../requirements.txt) in a compatible environment. Use a fresh working directory for each inference run.

1. Prepare the images from local originals named by photo ID. The first command checks eight birds and their paired backgrounds. The second prepares 2,802 test crops and masks and a bank of 1,065 backgrounds. To fetch the referenced photos from iNaturalist Open Data instead, replace `--originals PATH_TO_ORIGINALS` with `--download`. This explicitly opts into downloads. The script checks the archived source hashes and stops if a photo is unavailable or has changed. It supports resuming an interrupted build.

```sh
python analysis/prepare_inputs.py --originals PATH_TO_ORIGINALS --data run/v2-data --smoke
python analysis/prepare_inputs.py --originals PATH_TO_ORIGINALS --data run/v2-data
```

2. Supply the ResNet-50 weights under `run/v2-data/models` and the EUPE weights and EUPE Git checkout under `run/eupe`. The following command downloads missing model files and checks both weight digests and the EUPE revision. Omit `--download` to verify local files only. Git must be installed.

```sh
python analysis/prepare_weights.py --data run/v2-data --eupe run/eupe --download
```

3. Check the pilot and run the two image experiments. Keep the batch size at 12. The scripts stop if the pilot classifications differ from the archived baseline. The color script checks that every visible foreground pixel remains unchanged. Different numerical environments can affect predictions near decision boundaries.

```sh
python analysis/interventions.py --repo . --data run/v2-data --eupe run/eupe --out run/pilot --pilot
python analysis/check_pilot.py --features run/pilot/pilot_features.npz
python analysis/interventions.py --repo . --data run/v2-data --eupe run/eupe --out run/grayscale
python analysis/color/color_test.py --repo . --data run/v2-data --eupe run/eupe --out run/color
python analysis/verify_masks.py . run/v2-data
python analysis/color/qc/audit_pixels.py --repo . --data run/v2-data --script analysis/color/color_test.py --predictions run/color/color_predictions.npz
```

4. To summarize these new outputs separately from the published arrays, run the commands below. The saved validation logits are sufficient to repeat model selection. Rebuilding those logits from the original V2 validation features uses [check_retention.py](check_retention.py) with `--features` and `--export-logits`.

```sh
python analysis/summarize.py . run/grayscale/interventions.npz run/grayscale
python analysis/color/prototypes/train_chroma.py . run/v2-data run/prototypes
python analysis/color/summarize_color.py . run/color/color_predictions.npz run/prototypes/prototypes.csv run/color
python analysis/color/transitions.py . run/color/color_predictions.npz run/color
```

[Photographer groups](authorstudy/README.md) · [Background color prototypes](color/prototypes/README.md) · [Pixel checks](color/qc/README.md) · [Original V2 experiment](../v2/README.md)
