# tLaSDI-pGFINN for Fracture Prediction in Heterogeneous Materials

This repository accompanies the paper **“Thermodynamically Consistent Machine Learning for Fracture Prediction in Heterogeneous Materials”** by Muhamad Alim, Xiaolong He, Mei-Na Tsao, Chi-Hua Yu, and Jiun-Shyan Chen.

## Overview

Thermodynamically Consistent Latent Dynamics Identification (tLaSDI) for parametric systems is introduced to predict fracture patterns and evolution in heterogeneous materials. The model learns the thermodynamic state variable in a lower-dimensional latent space using parametric GENERIC Formalism-Informed Neural Networks (pGFINNs) that enforce key thermodynamic principles, such as total energy conservation and entropy generation. This model embeds physics into the neural network architecture using a hard-constraint method that inherently complies with the underlying thermodynamic principles. The proposed tLaSDI-pGFINNs is further enhanced by a Geometry-Conditioned Autoencoder in learning the geometry configuration for effective geometry-guided learning. The energy and entropy evolution histories demonstrate that the model preserves the thermodynamic constraints on unseen testing samples. The numerical results further demonstrate that tLaSDI-pGFINNs more accurately predicts the fracture patterns and their subsequent evolution than the purely data-driven Autoencoder Long Short-Term Memory (AE-LSTM) and the Autoencoder DeepONet (AE-DeepONet) models, while exhibiting fewer violations of the crack irreversibility condition than all models considered, including the Universal Physics Transformers (UPT).

## Numerical examples and data sources

The paper considers three fracture examples. Refer to Section 5 of the paper for problem definitions, boundary conditions, and evaluation procedures.

| Example | Problem | Data origin | Availability / documentation |
| --- | --- | --- | --- |
| **1** | Single-cavity fracture under varying external tensile tractions | Previously published phase-field simulation dataset described by **Hakimzadeh et al. (2025)**, cited in paper Section 5.1. | Link to be included. |
| **2** | Single-inclusion fracture with varying inclusion locations and diameters | Finite-element / phase-field fracture simulations generated for this study. | Associated data and input files are included in this repository. Please see below for more details. |
| **3** | Multiple-inclusion fracture with varying crack initiation locations | Previously published dataset described by **Hakimzadeh et al. (2025)**, cited as the data source in paper Section 5.3. | Link to be included. |

The availability and reuse terms of externally sourced datasets are determined by their original providers. 

### Example 1: Single-cavity fracture

A square specimen containing a cavity and pre-existing short cracks is subjected to varying tensile boundary loading. The dataset originates from the previously published phase-field fracture study cited in Section 5.1 of the paper. The dataset contains a split of **800 training, 50 validation, and 50 testing samples**, with **45 snapshots per sample** on an **80 × 80** grid. **The data for this example are provided in data/example1.** Consult the cited source for original data availability and licensing.

<img src="https://github.com/muhamadalimm6-byte/tLASDI-pGFINN-for-Fracture-Prediction/blob/main/fig/example1/example1_setup.png" alt="Problem Setup" width="200">
<img src="https://github.com/muhamadalimm6-byte/tLASDI-pGFINN-for-Fracture-Prediction/blob/main/fig/example1/example1_soln.png" alt="Fracture Solution" width="850">

### Example 2: Single-inclusion fracture

A heterogeneous specimen with a single inclusion is simulated for varying inclusion positions and diameters. The resulting damage-field histories are used to study geometry-aware fracture prediction. The dataset contains **400 samples**, with **48 snapshots per sample** on an a **120 × 120** grid. **The FEM-generated data for this example are provided in data/example2. The COMSOL FEM simulation files and scripts are provided in data/example2/generation.**

<img src="https://github.com/muhamadalimm6-byte/tLASDI-pGFINN-for-Fracture-Prediction/blob/main/fig/example2/example2_setup.png" alt="Problem Setup" width="200">
<img src="https://github.com/muhamadalimm6-byte/tLASDI-pGFINN-for-Fracture-Prediction/blob/main/fig/example2/example2_soln.jpg" alt="Fracture Solution" width="850">

### Example 3: Multiple-inclusion fracture

This example studies crack propagation in a domain containing multiple inclusions, with a varying initial notch location. The dataset originates from the previously published study cited in Section 5.3 of the paper. The dataset contains **500 samples**, with **30 snapshots per sample** on a **128 × 64** grid. **The data for this example are provided in data/example3.** Consult the cited source for original data availability and licensing.

<img src="https://github.com/muhamadalimm6-byte/tLASDI-pGFINN-for-Fracture-Prediction/blob/main/fig/example3/example3_setup.jpg" alt="Problem Setup" width="150">
<img src="https://github.com/muhamadalimm6-byte/tLASDI-pGFINN-for-Fracture-Prediction/blob/main/fig/example3/example3_soln.png" alt="Fracture Solution" width="850">

## Code and reproducibility

The repository is intended to provide the source code, model configurations, and scripts associated with the numerical experiments. Refer to the files available in the repository for implementation details. To reproduce reported results, use the provided scripts in respective example folders. 


## Requirements

The reference environment uses Linux x86-64, Python 3.11.7, and PyTorch 2.9.0 built for AMD ROCm 6.3. From the repository root:

```bash
conda env create -f environment.yml
conda activate example2-fracture
```

See [environment.yml](environment.yml) for the pinned dependencies. GPU training requires a supported AMD GPU and host driver. The supplied environment is not an NVIDIA CUDA environment. CPU evaluation and a two-epoch CPU training smoke test on a small subset have been verified in the matching Python environment.


## Example and Data

The postprocessed datasets used for training, validation, and testing are organized under [Data/](Data/). If you want to start from the original simulation data instead, see [datareference.json](datareference.json) for the source references and download links. The Example 2 download link is still a placeholder. Download the original data and postprocess it yourself to match the split formats below before running the training script.

Example 2 uses `120 × 120` RGB fracture fields, with 48 frames per trajectory. Place these files in `Data/data_example2/`:

| File | Split | Cases |
| --- | --- | ---: |
| `example2_fracture_training.p` | Training | 320 |
| `example2_fracture_validation.p` | Validation | 40 |
| `example2_fracture_testing.p` | Held-out testing | 40 |

Example 3 uses JHU two-inclusion `128 × 64` RGB fracture fields, with 30 frames per trajectory. Place these files in `Data/data_example3/`:

| File | Split | Cases |
| --- | --- | ---: |
| `Example3_training.npz` | Training archive | 900 |
| `Example3_validation.npz` | Validation | 50 |
| `Example3_testing.npz` | Held-out testing | 50 |

pGFINN requires a conditioning parameter vector for each case. When preparing your own datasets, keep those vectors in the same order as the trajectories and include them in each split (`param` in the Example 2 pickle files, `mu` in the Example 3 NPZ files). Keep a `parameters.json` alongside each dataset, following the [Example 2 parameter table](Data/data_example2/parameters.json) or the [Example 3 parameter table](Data/data_example3/parameters.json). These tables determine how many cases are selected from the training and validation splits; they do not replace the conditioning vectors stored in the data files. For Example 3, the table preserves the archived selection of the first 501 of the 900 training cases.

## Citation
Please cite the paper when using this repository and cite the original data publications when using data from Examples 1 or 3. 

Muhamad Alim, Xiaolong He, Mei-Na Tsao, Chi-Hua Yu, and Jiun-Shyan Chen. *Thermodynamically Consistent Machine Learning for Fracture Prediction in Heterogeneous Materials*. https://arxiv.org/abs/2610.20614
