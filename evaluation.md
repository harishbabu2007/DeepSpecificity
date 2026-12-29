# Model Evaluation

This document describes how to prepare the validation data, generate the model input `.npz` files, and reproduce the reported DeepSpecificity validation metrics.

## 1. Dataset split

| Split                | File                                   | PDB IDs |
|----------------------|----------------------------------------|--------:|
| Training             | `specificity_train.json`               |  20,027 |
| Validation           | `specificity_evaluation_valid1.json`   |     181 |
| Validation           | `specificity_evaluation_valid2.json`   |     175 |
| **Validation total** |                                        | **356** |

The training and validation PDB ID lists are disjoint. The two validation lists are also disjoint from each other.

**The JSON files are split lists, not preprocessed datasets.** Each entry identifies a PDB structure assigned to a split. It does not guarantee that the structure will successfully pass preprocessing or produce a usable sample. The preprocessing pipeline applies structural, sequence, and data-quality checks; structures can be rejected or fail during feature generation. Consequently, the number of `.npz` files generated can be substantially smaller than the number of PDB IDs in the split files.

## 2. Download the validation PDB structures

Run the code in `preprocessing/download_pdb_files.py` with the necessary arguments to download the structures corresponding to the validation split.

you can find the files `specificity_evaluation_valid1.json` and `specificity_evaluation_valid2.json` in the data availability. The evaluation described below must use only PDBs from these two validation lists.

Training split file can also be found in the same directory

## 3. Generate the validation `.npz` files

The raw PDB files must be converted into the feature `.npz` files consumed by the validation dataset loader. Do this before running `validate_model.py` with the necessary arguments.

1. Open `preprocessing/preprocess_dataset.py`.
2. Edit the directory settings near the bottom of the script to point to the directory containing the downloaded **validation PDB files** and to the desired output directories:
   - `PDB_DIRECTORY`: directory containing the downloaded validation `.pdb` files.
   - `OUTPUT_DIRECTORY`: destination for generated `.npz` files.
   - `HYDROGENATED_DIRECTORY`: destination for hydrogenated/processed PDB files.
3. Check that the motif-annotation JSON paths loaded by the script correspond to the intended validation annotations and are accessible from the working directory. Do not accidentally use training PDB files as preprocessing inputs.
4. Run the preprocessing script from the `preprocessing/` directory, using the repository's configured Python environment:

   ```bash
   cd preprocessing
   python preprocess_dataset.py (with args)
   ```

The script processes the PDB files in the configured input directory and writes the generated `.npz` files to the configured output directory. It reports the total number of input files, successful conversions, rejected structures, and failed conversions.

> **Important:** A PDB ID appearing in a validation JSON file does not imply that an `.npz` file will be generated for it. Some structures may be rejected by the validation/preprocessing checks or fail during feature extraction. The final evaluation sample count is therefore determined by the successfully generated and available `.npz` files, not by the original split-list size.

## 4. Run model validation

After the validation `.npz` files have been generated and placed in the directory expected by the validation dataset loader, run:

```bash
python validate_model.py \
    --checkpoint checkpoints/best_model__v1.0.pt \
    --val_dir data/processed/
```

If you changed `OUTPUT_DIRECTORY` in `preprocess_dataset.py`, make sure `--val_dir` points to that same generated `.npz` directory. Run the command from the repository root unless the script's path handling specifies otherwise.

## 5. Evaluated checkpoint and sample count

The reported evaluation used:

| Field                          | Value                             |
|--------------------------------|-----------------------------------|
| Checkpoint                     | `checkpoints/best_model__v1.0.pt` |
| Checkpoint epoch               | 194                               |
| Evaluated samples              | 43                                |
| Samples with reference PWMs    | 41                                |
| Samples without reference PWMs | 2                                 |

All 43 evaluated samples came exclusively from the two validation splits. No samples from `specificity_train.json` were included in this evaluation.

The 43 samples are the validation structures that were available after preprocessing and filtering. They are not the full set of 356 PDB IDs in the original validation split lists.

## 6. Results

### All evaluated samples

| Metric       |   Result |
|--------------|---------:|
| Average loss | 0.562909 |
| Mean MAE     |   0.0568 |
| Median MAE   |   0.0408 |
| Minimum MAE  |   0.0129 |
| Maximum MAE  |   0.2186 |
| Mean JSD     |   0.0446 |

### Samples with reference PWMs

The following metrics are calculated over the 41 samples with reference PWMs.

| Metric         |          Result |
|----------------|----------------:|
| Average loss   |        0.583611 |
| Mean MAE       |          0.0586 |
| Median MAE     |          0.0425 |
| Minimum MAE    |          0.0129 |
| Maximum MAE    |          0.2186 |
| Mean JSD       |          0.0462 |
| Motif recovery | 0.8680 (86.80%) |

Motif recovery is the fraction of aligned positions at which the predicted top-scoring nucleotide matches the reference top-scoring nucleotide.

### Samples without reference PWMs

Only two samples fell into this category, so these subgroup metrics should be interpreted cautiously.

| Metric       |   Result |
|--------------|---------:|
| Average loss | 0.138509 |
| Mean MAE     |   0.0186 |
| Median MAE   |   0.0186 |
| Minimum MAE  |   0.0133 |
| Maximum MAE  |   0.0239 |
| Mean JSD     |   0.0116 |

## 7. Interpretation and limitations

- These are validation metrics for the specified checkpoint on the 43 samples that survived preprocessing and were available to the validation loader.
- The original validation split contains 356 PDB IDs, but only 43 samples were evaluated in the reported run.
- The PDB ID lists establish PDB-level separation between training and validation. These results should be described as **PDB-disjoint validation performance**.
- The available split files and overlap checks do not establish transcription-factor-family-held-out evaluation. No family-level generalization claim is made.
- The no-PWM subgroup contains only two samples and is too small for strong conclusions.