# Independent image checks

Run from a directory that contains the color intervention source. No GPU or model fitting is required. Use Python 3.11 with NumPy, OpenCV and Pillow. Set the three paths to the local repository, V2 data and color experiment script.

```sh
python -B audit_pixels.py --repo /path/to/ML_BIRD --data /path/to/ML_BIRD_V2 --script /path/to/color_test.py
```

Optionally add `--predictions /path/to/color_predictions.npz` to verify the dimensions, class range, row order and view order of the completed predictions. The stored pixel audit does not require this optional file.

The script inspects the first test row per species in manifest order, giving 20 foregrounds × 2 scenes × 9 interventions = 360 transformed composites. Rows were chosen by species and order, independent of predictions. The CPU check reads the original bird and mask through Pillow. To validate the generated images independently, it computes rotation in a complex chroma plane with a shared gamut bound, re-estimates class centroids from the 339 Train crops in double precision and compares sorted joint RGB triplets inside each visible 8-by-8 block. The source script also checks the foreground and the luma-preserving variants at runtime for all generated inputs.

- All 7,592,490 tested foreground-pixel occurrences retained their original RGB triplet.
- The maximum absolute digital luma error across the rotated views, the matched control and the two tint conditions was 0.495 on a 0–255 scale. This concerns gamma-coded RGB luma, not physical or perceived brightness.
- Every visible block retained its joint RGB histogram under shuffling. Across these 40 scenes, 92.83% of visible pixels changed RGB value after permutation.
- Each ablated channel was zero on the visible background while both remaining channels were unchanged. The mean luma reductions in this sample were 39.04, 80.35 and 13.44 for red, green and blue removal, respectively. Their effects cannot be interpreted as channel importance at equal brightness.
- Some PNGs emitted an embedded profile warning. Pixel comparisons use stored RGB codes with no color-management transformation.

The independent audit covers the sample, not a complete re-run. Because two tints use species-specific training means, they can differ in both hue and chroma magnitude. The rotation comparison should use the matched gamut control. Shuffling may introduce block boundaries and changes high-frequency structure.
