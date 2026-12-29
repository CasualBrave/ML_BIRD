# Photographer credit and species composition

This is a post-hoc analysis of saved ML_BIRD V2 predictions. From the repository root, use Python 3.11 and NumPy to regenerate the aggregate tables.

```sh
python analysis/authorstudy/credit_analysis.py . run/photographers
```

- `credit_support.csv` gives the number of test photos in each species and overlapping analysis subset. Only the first four frequency bins form a partition. The species indices follow `v2/frozen/dataset.json`.
- `credit_metrics.csv` gives Original, Same, Cross, Both and Flip in percent. The program first averages each photo across the three training seeds. The photo-weighted estimate averages all photos in a subset. The species-weighted estimate averages photos within each species and then averages those 20 species means with equal weight. Exact credit strings, counted on Train foreground photos, identify groups. Credits need not correspond one-to-one to people. No individual identifiers are exported.
- `credit_differences.csv` reports unseen minus seen, in percentage points, using equal species weights. Deltas use unrounded inputs. Both estimates are calculated directly and checked against inverse-frequency weighting. Additional checks compare V2 headline metrics and the held-out subset's photo-weighted Cross improvements.

## Results

Each of the four training-frequency groups covered all 20 species. The smallest species-by-bin cell had five photos. In this snapshot, test credits absent from Train foregrounds were also absent from Probe and Validation foregrounds.

|Train photos per credit|Credits|Test photos|ResNet Original|ResNet Cross|EUPE Original|EUPE Cross|
|---|---:|---:|---:|---:|---:|---:|
|0|240|559|85.85|65.97|85.94|62.95|
|1–9|82|438|85.67|60.80|85.68|62.73|
|10–99|17|658|85.34|68.46|84.87|62.04|
|100 or more|2|1,147|82.75|61.02|82.03|57.38|
|All seen|101|2,243|84.83|62.82|84.45|59.90|
|Seen without two largest credits|99|1,096|85.71|65.23|85.53|62.79|

All entries in the last four columns are species-weighted ERM accuracy in percent. The last two rows pool the relevant photos within each species before averaging over species.

For ERM, the unseen-minus-seen difference in species-weighted Cross accuracy was +3.14 pp on ResNet-50 and +3.05 pp on EUPE. Removing the two largest test credits from the seen group reduced these differences to +0.74 and +0.16 pp. The corresponding Original differences went from +1.02 and +1.49 pp to +0.14 and +0.41 pp. Equalizing species weights removes differences in species proportions. It leaves within-species variation in distance, framing, location and lighting. The findings describe this sample and cannot establish whether the classifiers used photographic style.

Group DRO's Cross gain over ERM on the 559 unseen-credit photos was +10.84 and +10.54 pp under equal species weighting. Under equal photo weighting, the same gain was +11.99 and +12.64 pp as in the original analysis. This within-subset method comparison answers a different question from the unseen-versus-seen ERM contrast.
