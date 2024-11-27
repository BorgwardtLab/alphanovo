# Data organization alphapeptseq
Here we provide an overview of the data in `/fs/pool/pool-mann-borgwardt/alphapeptseq/` (or `/u/phih/data/alphapeptseq/` on Raven)
**Note: the validation sets of casanovo are leaky, so the val set contains sequences that occur in the training set. Only where _filtered is present, was there a process of filtering out the training set sequences from the validation set.**

# `casanovo/` folder
- `casanovo/massive_dump`: the original data from the crawler located in [this script](https://github.com/BorgwardtLab/casanovo/blob/main/download_massive.py).
- `casanovo/massive_dump_chunked_mgf`: 5 random 20%-10%-5%-1% of MassiveKB PSMs and debugging toy dataset of the data in mgf format
- `casanovo/massive_dump_chunked_hdf`: 5 random 20%-10%-5%-1% of MassiveKB PSMs and debugging toy dataset of the data in hdf format
- `casanovo/massive_dump_hdf`: Full massiveKB dataset in hdf format
- `casanovo/massive_dump_mgf`: Full massiveKB dataset in mgf format
- `casanovo/ninespecies_mgf`: 9 species dataset in mgf format
- `casanovo/ninespecies_hdf`: 9 species dataset in hdf format
- `casanovo/massive_tsv_metadata`: metadata of the original data, including the files we couldn't download from the website.

# `massive/` folder
This folder contains filtered versions of the massiveKB dataset.
- `massive/filtered_from_metaptcm_validation`: ninespecies dataset without sequences that occur in metaptcm
- `massive/filtered_validation`: ninespecies dataset without sequences that occur in massive
- `massive/training`: same as  `casanovo/massive_dump_hdf`
- `massive/validation`: same as `casanovo/ninespecies_hdf`

# `metaptcm/` folder
This folder contains the metaptcm dataset.
- `metaptcm/v0.2/filtered_validation`: validation set of metaptcm without sequences that occur in the metaptcm training set
- `metaptcm/v0.2/source`: source data from metaptcm
- `metaptcm/v0.2/training`: training set of metaptcm
- `metaptcm/v0.2/validation`: intermediate set of metaptcm that could contain sequences from the training set
