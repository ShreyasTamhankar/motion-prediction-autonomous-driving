# Vehicle Motion Prediction — Comparative Study

A comparative analysis of vehicle trajectory prediction algorithms for autonomous driving.

**Seminar Electromobility SS 2023 | RPTU Kaiserslautern-Landau**  
Author: Shreyas Tamhankar 

---

## Models Implemented

| Model | Type | MSE |
|---|---|---|
| Constant Acceleration | Physics-based | 6.69 × 10⁻⁷ |
| Bicycle Model | Physics-based | 4.66 × 10⁻⁴ |
| MLP | Neural Network | 6.10 × 10⁻³ |
| LSTM | Recurrent Neural Network | 1.60 × 10⁻³ |
| XGBoost | Gradient Boosting | 3.37 × 10⁻⁵ |

---

## Dataset

This project uses the **inD Dataset** (not included).  
Request access at: [https://www.ind-dataset.com](https://www.ind-dataset.com)

Once downloaded, place files in:
```
code/data_preprocessing/dataset/data/
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run

```bash
python code/data_preprocessing/readDataset.py
python code/data_preprocessing/preProcessing.py
python code/data_preprocessing/dataPreparation.py
python code/training_and_testing/LSTM.py
python code/results_and_evaluation/plot.py
```

Or use the notebook:
```bash
jupyter notebook code/main.ipynb
```

---

## Report

Full report available in [`project_report/`](project_report/).
