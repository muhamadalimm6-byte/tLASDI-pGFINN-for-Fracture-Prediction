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



## Training

Run the training script from the repository root. Pass `--example 2` or `--example 3` to select the dataset, autoencoder, and training defaults.

For Example 3, the defaults reproduce the archived **training configuration**:

```bash
python train_fracture.py --example 3
```

The default uses 30,000 epochs, damage and geometry widths of `16 32 64 128` and `8 16 32 64`, a geometry latent size of 20, and a 10-layer width-40 pGFINN. It writes to `outputs/Fix_JH4_Cd16-32-64-128_Cg8-16-32-64_jac1e-11_dx1e-5_dz1e-5/`. This starts from scratch and does not guarantee identical weights or scores.

For Example 2, the following command starts a width-40 run using the archived architecture:

```bash
python train_fracture.py --example 2 \
  --device gpu --seed 0 \
  --layers 6 --width 40 --extraD_L 9 --extraD_M 9 \
  --dropout_AE 0.25 --weight_decay_AE 1e-8 \
  --batch_size 25 --trunc_period 8 --epochs 30000 \
  --run_name fracture_width40_retrain
```

The command reads the training and validation files and writes checkpoints and loss history to `outputs/fracture_width40_retrain/`. It starts from scratch. The script uses all visible GPUs on one node when `--device gpu` is selected.

`--device cpu --epochs 2` can be used for a smoke run on a small dataset with matching parameter rows. Reducing the epoch count alone does not reduce the dataset size. Resuming from a checkpoint via `--load_model` is not part of the verified workflow.

## Evaluation

After training, use the held-out testing file and point the evaluator at the training output directory. By default, it loads `model_best.pkl` and `model_best_AE.pkl` saved at the end of training. Only load trusted checkpoints, since the files contain serialized Python model objects.

```bash
python postproc.py --example 2 --split test --device cpu \
  --checkpoint-dir outputs/fracture_width40_retrain
```

The report includes mean relative L2 error and mean squared error over the predicted frames, excluding the initial frame. Per-case metrics are written to `testing_average_metrics_best.csv` under `postproc_test_best/` inside the training output directory, alongside plots of fracture evolution, latent dynamics, energy, and entropy.

For Example 3, pass `--example 3` and use the Example 3 output directory. To evaluate a numbered checkpoint, also pass `--epoch`.

## Description of Arguments

### Autoencoder and pGFINN

The training script selects the autoencoder based on `--example`:

- **Example 2** uses [model_AE_CG_AE_EX2.py](model/model_AE_CG_AE_EX2.py) for `120 × 120` images. It takes five channel widths per encoder or decoder.
- **Example 3** uses [model_AE_CG_AE_EX3.py](model/model_AE_CG_AE_EX3.py) for `128 × 64` images. It uses a different decoder layout and takes four channel widths per branch via `--channels_damage` and `--channels_geom`.
- [model_AE_CG_AE.py](model/model_AE_CG_AE.py) is only for loading older checkpoints saved before the two model files were split. Those checkpoints reference the original Python module name. Neither example uses this file when training from scratch or evaluating a newly saved checkpoint.

Both autoencoders use FiLM to condition the damage decoder on the geometry latent vector. You can tune each autoencoder with the training script's example-specific options without editing the model files.

For Example 2, you can add `--geometry_latent_dim 6 --film_hidden_dim 48 --film_activation silu`. Geometry and FiLM remain frozen in both examples unless you pass `--train_geometry` or `--train_film`. The tables below show the **Example 2 defaults**.

| Argument | Description | Default |
| --- | --- | --- |
| `--latent_dim` | Damage latent dimension | `5` |
| `--AE_activation` | Activation for the damage encoder and both decoders | `relu` |
| `--dropout_AE` | Autoencoder dropout rate | `0.2` |
| `--geometry_latent_dim` | Geometry latent dimension used for FiLM conditioning | `4` |
| `--damage_encoder_widths` | Damage encoder stage widths | `16 32 64 128 128` |
| `--damage_decoder_widths` | Damage decoder stage widths | `128 64 32 16 8` |
| `--geometry_encoder_widths` | Geometry encoder stage widths | `8 16 32 64 64` |
| `--geometry_decoder_widths` | Geometry decoder stage widths | `64 32 16 8 4` |
| `--geometry_encoder_activation` | Geometry encoder activation: `relu`, `leaky`, `silu`, or `gelu` | `relu` |
| `--film_hidden_dim` | Hidden width of each FiLM scale and shift network | `32` |
| `--film_activation` | FiLM hidden activation: `relu`, `leaky`, `silu`, or `gelu` | `relu` |
| `--train_geometry`, `--train_film` | Unfreeze geometry and FiLM separately | Both frozen |
| `--param_dim` | Number of conditioning parameters; Example 2 uses three | `3` |
| `--pgfinn_activation` | pGFINN activation | `tanh` |
| `--layers` | Number of pGFINN layers | `2` |
| `--width` | Width of pGFINN layers | `40` |
| `--extraD_L`, `--extraD_M` | Number of skew-symmetric matrices used to construct L and M | `3` each |
| `--xi_scale` | Initialization scale for the skew-symmetric matrices | `0.3333` |
| `--order` | Integrator: `1` (Euler), `2` (RK23), or `4` (RK45) | `2` |

### Training

| Argument | Description | Default |
| --- | --- | --- |
| `--device` | `gpu` or `cpu` | `gpu` |
| `--dtype` | `float` or `double` | `float` |
| `--seed` | Random seed | `0` |
| `--batch_size` | Time transitions per case in each batch | `150` |
| `--epochs` | Number of training epochs | `20000` |
| `--run_name` | Run subdirectory under `outputs/` | `DONCKU` when omitted |
| `--lr` | Initial pGFINN learning rate | `1e-3` |
| `--miles_lr`, `--gamma_lr` | Learning-rate decay interval and multiplier | `2000`, `0.99` |
| `--weight_decay_GFINNs`, `--weight_decay_AE` | Weight decay for pGFINN and the autoencoder | `0`, `1e-8` |
| `--lambda_r_AE`, `--lambda_geom` | Autoencoder reconstruction weight and geometry reconstruction multiplier | `1e1`, `1e-6` |
| `--lambda_jac_AE` | Jacobian loss weight | `1e-11` |
| `--lambda_dx`, `--lambda_dz` | Latent and physical dynamics consistency loss weights, respectively | `1e-5`, `1e-6` |
| `--trunc_period` | Stride used to subsample coordinates for Jacobian computations | `1` |
| `--update_epochs`, `--n_train_max` | Adaptive sampling interval and stopping threshold | `10000000`, `9` |

### Evaluation

| Argument | Description | Default |
| --- | --- | --- |
| `--split` | `train` or `test`; pass `test` for held-out scores | `train` |
| `--epoch` | Load `model_epoch_<epoch>.pkl` and `model_AE_epoch_<epoch>.pkl` | Omitted: load the final saved model pair |
| `--device` | `auto`, `cpu`, or `cuda`; PyTorch uses `cuda` for ROCm GPUs too | `auto` |
| `--example` | Select the dataset and image layout (`2` or `3`) | `2` |
| `--data-dir` | Directory containing the datasets | `Data/data_example<example>/` |
| `--checkpoint-dir` | Directory containing both model files | Required |
| `--output-dir` | Directory for CSVs and plots | `postproc_<split>_best/` or `postproc_<split>_epoch_<epoch>/` inside the checkpoint directory |

Run `python train_fracture.py --example 2 --help`, `python train_fracture.py --example 3 --help`, or `python postproc.py --help` for the command-line options.

## Citation
Please cite the paper when using this repository and cite the original data publications when using data from Examples 1 or 3. 

Muhamad Alim, Xiaolong He, Mei-Na Tsao, Chi-Hua Yu, and Jiun-Shyan Chen. *Thermodynamically Consistent Machine Learning for Fracture Prediction in Heterogeneous Materials*. https://arxiv.org/abs/2610.20614
