# Dataset provenance

OpenMx `twinData`: Australian adult twin biometric teaching dataset, 3,808 pair-level observations as documented at https://search.r-project.org/CRAN/refmans/OpenMx/html/twinData.html . The OpenMx package is distributed under Apache 2.0 (https://cran.r-project.org/package=OpenMx). Check the dataset's applicable terms before reuse or redistribution; package licensing does not necessarily establish rights in every underlying dataset. The private project package includes a minimal six-column CSV converted from the R file supplied by the user. Raw records and trained weights are excluded from public Git tracking by default.

CSV mirror: https://csvbase.com/rmirror/twinData/details (download URL: https://csvbase.com/rmirror/twinData.csv). Review source and terms. If the mirror is unavailable, install R from https://cran.r-project.org/ and run these commands in R:

```r
install.packages("OpenMx")
data("twinData", package="OpenMx")
write.csv(twinData, "twinData.csv", row.names=FALSE)
```

Then run `python setup_data.py --confirm-terms --csv twinData.csv` from the project folder, adjusting the path if needed.

Required columns: fam (family ID), age (years), zyg (1–10), ht1/ht2 (metres), wt1/wt2 (kg). No names or medical identifiers are needed. The original documentation references Martin & Jardine (1986) and Martin et al. (1986), *Proceedings of the National Academy of Sciences* 83, 4364–4368. Retain attribution.

## Local conversion

Input: user-supplied `twinData.rda`, R XDR serialization version 3, XZ-compressed. The conversion extracted fam, age, zyg, ht1, ht2, wt1, wt2; numerical zyg codes were cross-checked against the named zygosity factor. Original file SHA-256: `57c669b2c5f038fa4776d90c9bd50ea63bc8a7cac42e2fca2218c93220b8faad`.
