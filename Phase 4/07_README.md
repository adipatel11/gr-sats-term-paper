# GR-SATS: Group-Robust Shift-Aware Temperature Scaling for Adapted Medical Foundation Models

Phase 4 submission for CSE 8673 (Machine Learning), Mississippi State University, Fall 2026.
Team: Biomedical ML Group. Author: Adit Patel (adp543). Instructor: Dr. Sravani Kurma.

This project asks whether a calibrator fit on clean skin images still works when the images get corrupted, and whether it works for every patient group and not just on average. GR-SATS is a post-hoc calibrator that gives each image its own temperature based on how far the image is from the training data (a k-nearest-neighbor shift score). It is fit to minimize the worst group's negative log-likelihood (NLL) instead of the average NLL. I test it on DINOv2 and BiomedCLIP, adapted with linear probing (LP) or LoRA, on HAM10000 and Fitzpatrick17k-C with the 15 MedMNIST-C dermatology corruptions. That makes 8 settings (2 datasets x 2 backbones x 2 adaptation types), and every model is trained with 3 seeds.

The code is also on GitHub at https://github.com/adipatel11/gr-sats-term-paper (public). The Colab notebooks clone that repo.

## Project structure

```
01_Overleaf_Project/        the full Overleaf project: main.tex, references.bib, ACM class
                            files, figures/ (PDF), tables/ (LaTeX made by make_tables.py),
                            literature_list.csv
02_Final_Research_Paper.pdf compiled paper
03_Research_Poster.pptx     Phase 3 single-slide poster
04_Source_Code/             all code, see below
05_Experimental_Results/    result files for all 8 settings, plus the linear probe outputs
06_Figures/                 paper/ has the paper figures as PNG, poster/ has the poster figures
07_README.md                this file
08_Supporting_Files/        data/ split and label CSVs, get_reference_papers.py, Reference_Papers/
```

### 04_Source_Code

| File | What it does | Where it runs |
| --- | --- | --- |
| `config.py` | paths and every setting from the paper (seeds, LoRA settings, k = 10, folds, bootstrap count, corruption families) | |
| `data.py` | loads HAM10000 and Fitzpatrick17k-C with their splits, labels and groups | |
| `models.py` | the two backbones and the LoRA layers | |
| `metrics.py` | AUC, NLL, Brier score, ECE (overall and per group) and debiased ECE | |
| `check_data.py` | prints image counts, which should match Table 4 of the paper | CPU |
| `extract_features.py` | saves frozen backbone features | GPU |
| `train_probes.py` | trains the linear probes on the saved features | CPU |
| `train_lora.py` | trains the LoRA models | GPU |
| `corrupt_extract.py` | applies the 15 corruptions at 5 severities to the validation and test images and saves every model's outputs | GPU |
| `calibrate.py` | fits TS, GR-SATS, DAC, AAR and the other main calibrators with 5-fold cross-fitting and runs the bootstrap | CPU |
| `calibrate_extra.py` | the extra baselines, ablations and oracles. It also refits the `calibrate.py` methods and checks them against `results/` | CPU or GPU |
| `rank_tests.py` | Friedman and Nemenyi tests, the H2 check, and the pooled bootstrap success test over all 8 settings | laptop |
| `make_tables.py` | makes the LaTeX tables in `tables/` and the figures in `figures/` from `results/` | laptop |
| `make_poster_figures.py` | makes the poster figures from `results/` | laptop |
| `test_code.py` | unit tests (18 tests) | laptop |
| `notebooks/01` to `05` | the Colab notebooks I actually ran, saved with their outputs | Colab T4 |
| `requirements.txt` | package versions | |
| `results/`, `figures/`, `tables/` | the same results, figures and tables as in 05, 06 and 01. They are kept here because `make_tables.py` and `calibrate_extra.py` read `results/` from this folder | |

`make_simple_poster_figures.py` made an earlier draft of the poster and is not needed for the final results.

## Dependencies

You need Python 3.12 or newer, because the pinned numpy does not install on older versions.

```
cd 04_Source_Code
pip install -r requirements.txt
pip install --no-deps medmnistc==0.1.0
```

`medmnistc` is installed with `--no-deps` because it pins an old scikit-image that does not build on new Python versions. Its motion blur needs ImageMagick (`brew install imagemagick` on a Mac, `apt-get install libmagickwand-dev` on Colab or Ubuntu).

The versions in `requirements.txt` are the ones I checked the tests, `rank_tests.py`, `make_tables.py` and the corruptions with on a laptop (Python 3.14, macOS, November 23, 2026). The models were trained on Google Colab in November 2026 with Colab's own preinstalled versions, which I did not save. If the pinned versions clash with Colab, skip `requirements.txt` there and run `pip install open_clip_torch transformers wand pytest`. The notebooks already do this.

The backbones download automatically the first time they are used. DINOv2 ViT-B/14 comes from torch hub and BiomedCLIP ViT-B/16 comes from Hugging Face through open_clip.

## Datasets

The images are not included because the datasets are several GB and their licenses do not allow sharing copies. The split and label files I used are in `08_Supporting_Files/data/`.

- **HAM10000**: download from the Harvard Dataverse, https://doi.org/10.7910/DVN/DBW86T. The splits come from DermaMNIST-C (`DermaMNIST-C.csv`).
- **Fitzpatrick17k-C**: the cleaned Fitzpatrick17k from Zenodo, https://doi.org/10.5281/zenodo.11101337. The images come from the original Fitzpatrick17k (https://github.com/mattgroh/fitzpatrick17k). The splits and labels are in `Fitzpatrick17k-C.csv`.
- **MedMNIST-C corruptions**: https://github.com/francescodisalvo05/medmnistc-api, installed as the `medmnistc` package. The corrupted images are made on the fly from a fixed seed, so nothing needs to be downloaded.

`config.py` looks for the data in a folder called `data/` next to the code folder, so make one at the top of the unzipped submission:

```
data/
  DermaMNIST-C.csv                  copy from 08_Supporting_Files/data/
  Fitzpatrick17k-C.csv              copy from 08_Supporting_Files/data/
  HAM10000/dataverse_files/
    HAM10000_images_part_1/...jpg
    HAM10000_images_part_2/...jpg
  finalfitz17k/
    <md5hash>.jpg                   one file per image, named by the md5hash column
04_Source_Code/
...
```

The loader drops images with no recorded group like MEDFAIR (67 in HAM10000, 296 in Fitzpatrick17k-C), which leaves 9,948 and 11,098 images. Run `python check_data.py` to confirm the counts match Table 4 of the paper.

Model outputs (features, logits, LoRA weights, corrupted outputs) go to the folder in the `GRSATS_OUT` environment variable. If it is not set, they go to `code/outputs/` next to the code folder. The notebooks set it to a Google Drive folder.

## Quick check without a GPU or the images

All the numbers in the paper come from the files in `04_Source_Code/results/`, so the tables, figures and statistical tests can be checked on a laptop in a few minutes. The tests check the data counts, so they need the two CSVs in `data/` (the images are not needed for this):

```
mkdir data
cp 08_Supporting_Files/data/*.csv data/
cd 04_Source_Code
python -m pytest -q          # 18 tests
python rank_tests.py         # should print the same thing as results/rank_tests.txt
python make_tables.py        # remakes tables/ and figures/
```

The remade tables should be identical to the ones in `01_Overleaf_Project/tables/`, and the figures should match `06_Figures/paper/`.

## Reproducing the full results

I ran everything on free Google Colab T4 GPUs, using the notebooks in `04_Source_Code/notebooks/` in this order:

1. `01_data_and_probes.ipynb`: extracts frozen features and trains the 12 linear probes (2 datasets x 2 backbones x 3 seeds).
2. `02_lora.ipynb`: trains the 12 LoRA models. This took about 2.4 T4 hours in total. If Colab disconnects, run it again and it picks up from the last epoch.
3. `03_corruptions.ipynb`: makes the corrupted outputs and runs `calibrate.py`. It starts with a pilot on HAM10000 linear probes, then does the other 3 settings.
4. `04_extra.ipynb`: runs `calibrate_extra.py` for the extra baselines, ablations and oracles.
5. `05_rebuild_and_extra.ipynb`: my Google Drive filled up during step 3, so most corruption files never got saved. This notebook remakes them on Colab's own disk, runs `calibrate_extra.py` on the remaining settings, and saves only the small result files.

Before running them, upload `HAM10000_images_part_1.zip`, `HAM10000_images_part_2.zip` and `finalfitz17k.zip` to a folder called `grsats` in Google Drive. Each notebook explains its own setup at the top. The notebooks clone the GitHub repo with a token stored as the Colab secret `GH_TOKEN`. Since the repo is public, a grader can also clone it without the token or upload `04_Source_Code` instead.

The same steps from a terminal, run inside `04_Source_Code`, with `ham` or `fitz` for `--dataset` and `dinov2` or `biomedclip` for `--backbone`:

```
python check_data.py
python extract_features.py --dataset ham --backbone dinov2
python train_probes.py     --dataset ham --backbone dinov2
python train_lora.py       --dataset ham --backbone dinov2
python corrupt_extract.py  --dataset ham --models frozen     # frozen, lora or both
python calibrate.py        --dataset ham --models frozen     # frozen or lora
python calibrate_extra.py  --dataset ham --models frozen
```

Repeat these for all 4 dataset and backbone pairs (`train_*` runs all 3 seeds) and both model types. When all 8 settings are in `results/`, run `rank_tests.py` and `make_tables.py`.

Corruptions use a seed made of the image, corruption and severity, so they come out the same on every run. The probe refit in notebook 3 matched notebook 1 exactly. GPU training is not bit-for-bit deterministic, so retrained LoRA models can differ slightly in the last digits.

## Experimental results (05_Experimental_Results)

There is one set of files per setting, named `{ham,fitz}_{frozen,lora}_*`, where `frozen` means the linear probes. Each row of the CSVs is one model, seed and method (or condition).

| File | Contents |
| --- | --- |
| `*_calibration.csv` | main metrics from `calibrate.py`: average and per-group NLL and Brier, worst-group NLL and Brier, clean ECE and AUC, corrupted AUC and accuracy, worst-group NLL at each severity |
| `*_bootstrap.csv` | paired bootstrap differences in worst-group NLL between GR-SATS and each primary comparison, with 95% intervals |
| `*_extra.csv` | everything in `*_calibration.csv` for all methods, including the extra baselines, ablations and oracles, plus results without the noise family, debiased ECE and per-group ECE |
| `*_detail.csv` | NLL and Brier for every method, corruption, severity and group |
| `*_reliability.csv` | reliability diagram bins (15 equal-mass bins) per group |
| `*_scores.csv` | mean shift score per group on clean and severity 3 to 5 images |
| `*_perimage.npz` | per-image predictions, used for the pooled bootstrap in `rank_tests.py` |
| `rank_tests.txt` | saved output of `rank_tests.py` (Friedman and Nemenyi test, H2, success test) |
| `linear_probe_outputs/` | outputs of notebook 1: frozen features, probe logits per seed, and clean results per probe (`*_lp_results.csv`) |

## Figures (06_Figures)

`paper/` has the figures in the paper as PNG. They are made by `make_tables.py` from the results files, except for the first two:

| File | Paper figure |
| --- | --- |
| `taxonomy.png` | Figure 1, taxonomy of the surveyed methods |
| `framework.png` | Figure 2, overview of the method |
| `brier.png` | Figure 3, worst-group Brier score and average NLL against severity |
| `cd.png` | Figure 4, mean rank of each method with the Nemenyi critical difference |
| `severity.png` | Figure 5, worst-group NLL against severity in each setting |
| `groups.png` | Figure 6, NLL of each group under clean-fit TS |
| `families.png` | Figure 7, worst-group NLL by held-out corruption family |
| `reliability.png` | Figure 8, worst-group reliability diagrams |
| `tradeoff.png` | Figure 9, worst-group and best-group NLL for each method |

Figures 1 and 2 are drawn with TikZ inside `main.tex`, so these two PNGs are 600 dpi crops of the compiled PDF. The PDF versions used in the paper are in `01_Overleaf_Project/figures/`. `poster/` has the figures and tables on the poster, made by `make_poster_figures.py`.

## Supporting files (08_Supporting_Files)

- `data/DermaMNIST-C.csv` and `data/Fitzpatrick17k-C.csv`: splits, labels and group attributes for both datasets
- `get_reference_papers.py`: downloads a PDF for every entry in `references.bib`
- `Reference_Papers/`: PDFs of the papers cited in the paper. They are not part of the Overleaf upload, which is why they are here and not in 01

## Building the paper

Upload the contents of `01_Overleaf_Project/` to Overleaf and compile with pdfLaTeX. Locally, `latexmk -pdf main.tex` inside that folder also works if you have a TeX install.
