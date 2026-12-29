# DeepSpecificity

DeepSpecificity is a structure-aware deep learning framework for
predicting the DNA binding specificity of transcription factors directly
from protein-DNA complex structures. Given a protein-DNA complex in
PDB format, the model predicts a Position Probability Matrix (PPM),
which can be converted into a Position Weight Matrix (PWM) for
downstream motif analysis and visualization.

The model is designed to learn structural determinants of protein-DNA
recognition rather than relying solely on DNA sequence information. It
combines protein structural features, DNA backbone geometry, DNA shape
descriptors, and protein-DNA interaction features using a
transformer-based architecture with cross-attention.

## Features

-   Structure-based prediction of transcription factor binding
    specificity
-   Transformer architecture with protein-DNA cross-attention
-   Incorporates DNA shape features and relative protein-DNA geometry
-   Automatic preprocessing pipeline from PDB structures
-   Predicts forward and reverse-complement binding motifs

## Installation

Clone the repository and install the required dependencies.

``` bash
git clone https://github.com/harishbabu2007/DeepSpecificity.git
cd DeepSpecificity
pip install -r requirements.txt
```

Alternatively, create a Conda environment using the provided
`environment.yml`.

Some preprocessing utilities depend on external structural biology
software, such as Reduce and 3DNA/DSSR. The repository includes 3DNA in
the preprocessing utilities. Reduce can be installed using Conda.

## Dataset Splits and Evaluation

The PDB lists in the `data availability` directory define the dataset
splits:

  Split        File                                     Number of PDB IDs
  ------------ -------------------------------------- -------------------
  Training     `specificity_train.json`                            20,027
  Validation   `specificity_evaluation_valid1.json`                   181
  Validation   `specificity_evaluation_valid2.json`                   175

These JSON files are **split lists**, not guarantees that every listed
PDB structure will be processed or included in model
training/evaluation. Structures may be excluded during preprocessing
when they do not satisfy the pipeline's structural, sequence, or
data-quality requirements. Consequently, the number of usable `.npz`
samples can be smaller than the number of PDB IDs listed in a split
file.

For the reported checkpoint evaluation, 43 samples from the two
validation splits passed preprocessing and were evaluated. The training
and validation PDB ID lists are disjoint.

See [`docs/evaluation.md`](docs/evaluation.md) for the PDB download,
preprocessing, `.npz` generation, and validation workflow, along with
checkpoint details and reported metrics.

## Model Checkpoints

Pretrained model checkpoints are **not** included in the repository.

The latest trained checkpoint can be downloaded from the **Latest
Release** section of this repository and placed inside the
`checkpoints/` directory before running inference.

## Running Inference

The repository includes an inference script that performs the complete
prediction pipeline starting from a protein-DNA complex.

Example:

``` bash
python inference.py \
    --pdb path/to/complex.pdb \
    --checkpoint checkpoints/best_model.pt
```

-   Refer to `inference.py` for more options.
-   Some sample PDBs are provided for inference.

The inference pipeline performs:

1.  Structure validation and preprocessing.
2.  Protein, DNA, and DNA shape feature extraction.
3.  Forward and reverse-complement prediction.
4.  Generation of predicted Position Probability Matrices (PPMs).

Predicted motifs can be converted to PWMs for visualization using
Logomaker.

## Repository Overview

-   `architecture/` - Transformer model implementation.
-   `preprocessing/` - Dataset generation and feature extraction
    utilities.
-   `inference.py` - End-to-end inference pipeline.
-   `trainer.py` - Model training script.
-   `losses.py` - Loss function implementation.
-   `utils.py` - Utility functions used throughout the project.
-   `docs/evaluation.md` - Evaluation protocol and reported validation
    metrics.

## License

This project is released under the MIT License.
