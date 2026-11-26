# Machine Learning Assignment 3

MLPs, CNNs, Autoencoders, SVMs and Clustering on CIFAR-10.

Name: Raushan Kumar
Roll number: p26cs0006
Repository: https://github.com/codewithraushan-ux-wq/ml-assignment3
Final commit hash: 8a2acba6410af6eca51ec0db73582b91e15b63e8 (code and results; the report PDF itself is added in the following commit)

## Random seed

The split seed is 260006: the numeric characters of the roll number p26cs0006,
in order (2, 6, 0, 0, 0, 6).

## Data split

`src/make_split.py` creates one stratified split of the 50,000 CIFAR-10 train
images into 45,000 train (4,500 per class) and 5,000 validation (500 per class)
images with seed 260006. The indices are saved to
`splits/cifar10_split_seed260006.npz` and every experiment loads this file.
The official 10,000-image test set is used only for final reported results.

## Setup

```
conda env create -f environment.yml
conda activate ml-assignment3
```

or

```
pip install -r requirements.txt
```

PyTorch is used CPU-only (CUDA is not required).

## Reproduction commands

```
python src/make_split.py
python src/q1.py
python src/q2.py
python src/q3.py
python src/q4.py
python src/make_figures.py
```

Each script writes per-epoch CSV logs and final metric JSON files to `logs/`
and figures to `figures/`. All reported numbers in the report come from these
files.

## Layout

```
src/          all code (common.py: data, training loop, evaluation)
configs/      fixed experiment settings
splits/       saved train/validation indices
models/       trained model weights (*.pt)
logs/         per-epoch CSV logs and final JSON results
figures/      generated figures and the script that makes them
report/       report.tex (source) and report.pdf (compiled)
```

## Results at a glance (test sets, evaluated once per trained model)

| Question | Experiment | Result |
| --- | --- | --- |
| Q1 | MLP-dense / MLP-big / MLP-local / permuted MLP | 0.5196 / 0.5235 / 0.5850 / 0.5249 |
| Q1b | label-noise memorisation (40 epochs) | val peaks 0.4874 @ep8, then falls to 0.419 while wrong labels reach 0.76 |
| Q2a | CNN vs MLP at matched params | 0.7335 vs 0.5196 |
| Q2b | pixel permutation | CNN 0.4476 (falls to MLP level), MLP 0.5249 |
| Q2c | translation 0/2/4/6 px | CNN 0.7335/0.5455/0.3940/0.2783, confident on errors |
| Q3a | AE val MSE, bn 16/64/256 | 0.26284 / 0.12287 / 0.04967 (bn256 selected) |
| Q3b | DAE bn256, sigma 0.5 | val MSE 0.06389 on corrupted inputs |
| Q3c | frozen CNN on corrupted / recon | 0.3785 → 0.5780 (clean AE) / 0.5819 (DAE) |
| Q3d | linear probes on latents | 0.3441 / 0.3888 / 0.4968 / DAE 0.5211 |
| Q4a | SVM on bn256 latents (10k subset) | rbf C=10 selected, val 0.523, test 0.5271 |
| Q4b | hardest pairs | cat/dog 404 err, automobile/truck 343, bird/deer 290 |
| Q4c | KMeans on latents | best k=10, silhouette -0.0033, ARI 0.061, Hungarian 0.2351 |

The linear kernel of the Q4 sweep uses `sklearn.svm.LinearSVC` (liblinear)
because libsvm's SVC does not finish in practical time at large C; the report
documents this. Q3 scripts are resumable: each phase (`python src/q3.py ae`,
`dae`, `eval`, or no argument for all) keeps per-epoch checkpoints under
`models/` and skips completed work.
