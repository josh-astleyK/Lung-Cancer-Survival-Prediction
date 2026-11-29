# Overall Survival Prediction after Radiotherapy for Non-Small Cell Lung Cancer

Trained deep learning (DeepSurv) model that predicts overall survival of patients with non-small cell lung cancer
(NSCLC) receiving radical radiotherapy, from ten pre-treatment variables.

## Paper

If you use this work, please cite:

Astley JR, Reilly JM, Robinson S, Wild JM, Hatton MQ, Tahir BA. **Explainable deep learning-based survival
prediction for non-small cell lung cancer patients undergoing radical radiotherapy**. *Radiotherapy and Oncology*,
2024;193:110084. [https://doi.org/10.1016/j.radonc.2024.110084](https://doi.org/10.1016/j.radonc.2024.110084)

The trained model here was retrained after publication using the study cohort.

## 1. Install

You need [conda](https://docs.conda.io).

```bash
git clone https://github.com/josh-astleyK/Lung-Cancer-Survival-Prediction.git
cd Lung-Cancer-Survival-Prediction
conda env create -f environment.yml
conda activate lung-survival
```

## 2. Prepare your data

A CSV file with one row per patient and these column names (see `example_patients.csv`, which contains invented
values):

| Column | Meaning |
|---|---|
| `Age` | Age in years |
| `Sex` | 1 = male, 2 = female |
| `Stage` | Overall stage (TNM 7th edition): 1, 2, 3 or 4 |
| `Chemo` | Chemotherapy: 0 = no, 1 = yes |
| `nlr_pretreatment` | Neutrophil-lymphocyte ratio before treatment |
| `PTV_Volume` | Planning target volume in cm³ |
| `heartmeandose` | Mean heart dose in Gy |
| `lungsmeandose` | Mean lung dose in Gy |
| `oesophagusmeandose` | Mean oesophagus dose in Gy |
| `Spinalcord_MeanDose` | Mean spinal cord dose in Gy |
| `patient_id` | Optional label, copied to the results |

All ten variables are required; missing values are not filled in. Use anonymised labels.

## 3. Run inference

```bash
python predict.py --input example_patients.csv
```

The trained model is loaded automatically and runs on a laptop CPU in seconds. Results are printed and saved to
`predictions.csv` (change the name with `--output`):

| Column | Meaning |
|---|---|
| `survival_6_months` ... `survival_60_months` | Predicted probability of being alive 6, 12, 24, 36 and 60 months (180 to 1800 days) after the start of radiotherapy |
| `median_survival_days` | First time, in 30-day steps, at which that probability is 50% or lower; `>1800` if it stays above 50% |

To also save each patient's survival curve:

```bash
python predict.py --input example_patients.csv --curves curves.csv
```

The prediction is the average of the ten networks from cross-validation. The average of the ten has not been tested
separately.

## Training on your own data (optional)

Add `Time` (days from the start of radiotherapy to death or last follow-up) and `Event` (1 = died, 0 = alive) to the
CSV, then:

```bash
python train.py --data patients.csv --out model/my_model.pt
python predict.py --input new_patients.csv --weights model/my_model.pt
```

Settings: two hidden layers (32 and 16 nodes), LeakyReLU, batch normalisation, dropout 0.1, batch size 80, Adam with
a learning rate from a learning-rate finder, early stopping, 70:10:20 splits (the split seeds are listed in
`train.py`).

## Intended use

Research use only. This is not a medical device and must not be used for clinical decision-making. The model was
developed on a single-centre cohort of 471 patients treated between 2010 and 2016 with 55 Gy in 20 fractions or 54 Gy
in 36 fractions, and has not been externally validated.
