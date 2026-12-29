# Do background colors distinguish the donor species?

From the repository root, use Python 3.11 and NumPy 1.25.2. The offline run reads per-channel integer sums from 339 training and 350 test backgrounds. Each crop has 512 × 512 pixels. Dividing by the pixel count recovers the channel means exactly.

```sh
python analysis/color/prototypes/train_chroma.py . results/color/donor_rgb_sums.npz run/prototypes --from-sums
```

To recompute those sums from the original background bank, run the following after preparing the V2 images. This also checks the selected crops against the frozen RGB digests.

```sh
python analysis/color/prototypes/train_chroma.py . run/v2-data run/prototypes-from-images
```

Both paths check the separation of training and test backgrounds by photo and observation. The group averages use training crops only.

## Design

For each empty crop, we average the signed chroma coordinates over the pixels. On RGB code values from 0 to 255, we use Y = 0.299R + 0.587G + 0.114B, U = (B − Y)/1.772 and V = (R − Y)/1.402. The transform is linear, so averaging RGB first gives the same result. A species prototype is the unweighted mean of its Train crop coordinates. Each Test crop receives the label of the prototype nearest in Euclidean distance. This measures whether average background color predicts the donor species before looking at how a bird classifier reacts to a tint.

- `prototypes.csv` includes 20 Train prototypes, sample counts, separation, bootstrap stability and Test recall. The focus is on color in an empty donor crop. Scores do not use the 2,802 foreground images.
- `pairwise.csv` contains the 190 unique distances between prototypes. Units refer to these signed U,V coordinates, not RGB intensity or a perceptual color scale.
- `chroma_check.json` contains the aggregate results.

## Interpretation

The Train bank supplied 339 unique crops. Among 350 unique Test crops, the nearest prototype identified the source species for 30 (8.57% micro accuracy, 8.58% mean recall across 20 species). Uniform guessing gives 5% on average. The crested serpent eagle contributed 12 of the 30 hits, and 12 species had no correct assignments. A species can have no hits even when its training mean lies near the center of the cloud.

With the 20 Train centers held fixed, species-stratified resampling of Test crops gave a 95% percentile bootstrap interval of 6.25–11.08% for mean recall. Randomly permuting Test predictions relative to their labels gave a one-sided Monte Carlo p-value of 0.0018. Each draw preserved the count of predictions and labels for every species. The permutation check assumes exchangeability and does not address shared photographers or locations.

Mean colors overlap. The median distance between a prototype and its closest neighbor was 1.09, while the median distance of a Train crop to its own prototype was 10.19. Across resampled Train banks, the median prototype displacement was 2.87. When both Train and Test crops were resampled independently within species and the centers were recomputed, the central 95% of resampled scores ranged from 3.89% to 10.30%. This last range is a stability diagnostic for the refitting procedure. All three Monte Carlo checks used 10,000 draws with seed 20261229.

There is a weak association for these fixed centers and considerable variation by species. This donor-only diagnostic cannot determine which cues the bird classifiers used. Colors estimated from a small set of donor crops can also be similar across species. Little response to a prototype swap would not rule out sensitivity to other color patterns.
