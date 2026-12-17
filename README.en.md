# ML_BIRD · Does a bird keep its label when the background changes?

[繁體中文](README.md) · [V2 report notes (Chinese)](v2/REPORT.md) · [PowerPoint](v2/presentation/ML_BIRD_V2_Final.pptx) · [Slides (PDF)](v2/presentation/ML_BIRD_V2_Final.pdf) · [Script and Q&A (Chinese)](v2/presentation/script.pdf)

We held the bird pixels and their position fixed and changed the background. On 2,802 V2 test pairs, Group DRO raised the share of pairs classified correctly in both scenes from **55.96% to 64.49%** for ResNet-50 and **51.84% to 60.12%** for EUPE ViT-Tiny/16. Accuracy on original photos fell by 2.34 and 4.96 percentage points respectively.

## Which experiment should I use?

| | [V1 release](https://github.com/CasualBrave/ML_BIRD/tree/v1.0) | [V2 presentation](v2/) |
| --- | --- | --- |
| Source | Taiwan iNaturalist, medium photos | Same 20 species, original files, snapshot frozen on 16 December 2026 |
| Input | Full frame at 256 × 256 | Square crop around the bird resized to 512 × 512 |
| Split unit | Observer and photo credit groups | Observation ID. Photographers may span splits |
| Foregrounds / test | 51,676 / 7,557 | 28,811 / 2,802 |
| Linear heads | 30, including ShortcutProbe | 24, including the post-hoc Mixed ERM control |
| Scores | [V1 metrics](reference/metrics.csv) | [Means](v2/results/summary.csv) · [Per seed](v2/results/by_seed.csv) · [Per species](v2/results/by_species.csv) |

The V2 test photos are a subset of the V1 test photos. Changes in sample composition and preprocessing prevent attributing version differences to resolution alone. The team's [analysis_v2](analysis_v2/README.md) studies V1 heads. The [V2 follow-ups](v2/supplement/) use separate training protocols and are excluded from the presentation tables.

## Replay V2 offline

From the repository root, use Python 3.11. The script verifies the saved feature vectors and 24 linear heads against all 201,744 recorded predictions for Original, Same and Cross. It needs no network access, training or GPU after NumPy is installed.

```sh
python -m pip install numpy==1.25.2
python v2/replay.py --full
```

[Rebuild an example](v2/README.md) · [Experiment tracker](https://github.com/CasualBrave/ML_BIRD/issues)

---

## V1 instructions

All commands below use the V1 inputs, models and protocol. The root `reproduce.py` continues to run V1.

We keep each Taiwanese bird's pixels and position fixed and replace its background with an empty crop from a photo of the same or a different species. Version 1 contains 20 species, 51,676 foreground photos, 1,069 real background crops and nine generated backgrounds. Across 7,557 held-out birds, changing the donor species changed **52.3% of ResNet-50 predictions and 59.9% of EUPE predictions** for the original-image baseline at the primary seed. [Metrics for all 30 fits](reference/metrics.csv)

## Try one bird

Team members with repository access can clone it. Use Git and Python 3.11 in a virtual environment.

```sh
git clone https://github.com/CasualBrave/ML_BIRD.git
cd ML_BIRD
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py sample
```

`check` verifies the frozen inputs, splits and saved heads offline. `sample` fetches a crested serpent eagle and two donor photos from iNaturalist, downloads the official encoders and predicts four views on CPU. It checks the composite pixels, prints the predictions and writes `sample.json` to the data directory. [Recorded predictions for this bird](reference/sample.json)

## Reproduce the formal experiment

```sh
python reproduce.py run
```

This downloads the listed photos, checks their original bytes, restores the paired images using the frozen masks, extracts features, trains the heads and evaluates 13 views. An interrupted download reuses verified files. If a source changes or disappears, the error identifies the photo and its URL. Allow 20 GB for data plus space for the Python environment.

| Task | Command or output |
| --- | --- |
| Restore only the formal inputs | `python reproduce.py prepare` |
| Run entirely on CPU | `python reproduce.py run --cpu` |
| Evaluate all 30 released heads without fitting them again | `python reproduce.py run --use-v1-heads` |
| Reuse the original SQLite image archive | `python reproduce.py run --from-shards "F:/data/taiwan_bird_backgrounds/formal"` |
| Follow the local stage, commit and settings digest | `run/status.json` under the data directory |
| Inspect metrics, predictions and selected epochs | `run/results/metrics.csv`, `run/results/*_predictions.npz` and `run/heads/` |

On Windows the data directory defaults to `F:\data\ML_BIRD` when `F:\data` exists. Other systems use `~/data/ML_BIRD`. Set `ML_BIRD_DATA` to choose another location. Use separate data directories to retain runs with different settings. Feature extraction uses CUDA when available, caps the process at 30% of device memory and falls back to CPU when needed. Different devices can change predictions near a decision boundary. [Recorded v1 environment](config/reference_environment.json)

## Architecture and training

| Stage | Version 1 |
| --- | --- |
| Select and segment | Taiwanese research-grade iNaturalist observations. YOLO11s-seg selects single birds, with alternate photos and Mask R-CNN recovering additional examples. The manifest records each photo URL, credit, license, SHA-256, species and split |
| Split and compose | Group by linked observer and photographer credits. Train 31,317, calibration 7,725, validation 5,077, test 7,557. Both encoders receive the same full-frame 256 × 256 images, masks, donor assignments and AI backgrounds |
| Encode | Frozen ImageNet V1 ResNet-50 with 2,048 global-average-pooled features. Frozen Meta EUPE ViT-Tiny/16 with a 192-dimensional CLS embedding. Each feeds a 20-class linear head |
| Fit and select | Original-only ERM, mixed-background ERM, Group DRO, DFR and ShortcutProbe. Three fixed seeds, 15 epochs per fit. Model selection combines mean and worst validation accuracy across 60 species-by-view groups before test scoring |

The [experiment settings](config/experiment.json) record input transforms, model revisions, weight hashes, learning rates and method settings. The [protocol](config/protocol.json) records seeds, grouping and primary outcomes. Source code covers [encoding](experiment/features.py), [training](experiment/train.py) and [evaluation](experiment/evaluate.py).

## Data and collaboration

Source photos are fetched from iNaturalist Open Data. Each retains its original CC0, CC BY or CC BY-NC terms and attribution. `frozen/` contains the source manifests, pairings, masks, AI atlas and fitted classifier heads. Both pretrained backbones are downloaded from their official sources and verified. The original report, figures and proposal are in the [v1 archive](history/v1). [Photo collection](https://registry.opendata.aws/inaturalist-open-data/) · [EUPE code and license](https://github.com/facebookresearch/EUPE)

Use [Issues](https://github.com/CasualBrave/ML_BIRD/issues) to see who owns each experiment. Open an experiment from the template, record the owner, setting change and status, then post the commit, key result and next step in the same issue so someone else can pick it up.
