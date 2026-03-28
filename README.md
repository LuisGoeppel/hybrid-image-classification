# Hybrid Image Classification (ML Project)

## Overview
This project compares three approaches for satellite image classification:

- Classical machine learning (handcrafted features + SVM)
- Deep learning (CNN)
- Hybrid multi-stream model (RGB + texture + color)

## Dataset
EuroSAT dataset

## Results

| Dataset | Classical | CNN | Hybrid |
|--------|----------|-----|--------|
| small  | 0.83     | 0.82 | **0.88** |
| medium | 0.85     | 0.91 | **0.94** |
| full   | 0.85     | 0.96 | **0.97** |

## Highlights
- Hybrid model outperforms both baselines
- Better parameter efficiency than CNN
- Interpretability via ablation studies

## Structure
- notebook.ipynb – main project
- figures/ – diagrams
- project_io.py – utilities
