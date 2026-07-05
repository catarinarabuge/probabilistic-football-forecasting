# Probabilistic Forecasting System for Portuguese Football Results

Academic project developed for the **Probabilistic Artificial Intelligence** course, as part of the Bachelor's Degree in Data Engineering and Data Science at the University of Coimbra.

This project applies probabilistic modelling techniques to predict Portuguese football match results and analyse uncertainty in decision-making. The system combines Bayesian Networks, probabilistic classifiers, uncertainty quantification, calibration analysis, conformal prediction and odds-based utility evaluation.

## Overview

The goal of this project is to develop a probabilistic prediction system for football match outcomes in the Portuguese league.

Each match can have one of three possible outcomes:

* **H** — home team wins
* **D** — draw
* **A** — away team wins

The project explores how team form, attacking performance, head-to-head history and betting odds can be used to model match outcomes and support decision-making under uncertainty.

## Main Features

* Data loading and preprocessing
* Feature engineering with discretized football-related variables
* Bayesian Network structure definition
* Parameter learning using probabilistic methods
* Probabilistic inference over match outcomes
* Naive Bayes classifier for match result prediction
* Logistic Regression model for comparison and optimization
* Calibration analysis using reliability diagrams
* Evaluation with Brier Score and Log Loss
* Conformal Prediction for uncertainty-aware prediction sets
* Bayesian Optimization for hyperparameter tuning
* Reject Option strategy for high-uncertainty cases
* Utility-based decision analysis using predicted probabilities and betting odds

## Dataset

The project uses a football dataset related to Portuguese league matches.

Each observation corresponds to a match and includes information such as:

* match date
* home team and away team
* goals scored by each team
* final result
* betting odds for home win, draw and away win
* recent team form
* goals scored and conceded in recent matches
* home and away performance indicators
* head-to-head history
* discretized variables for probabilistic modelling

The target variable is:

```text
result
```

with possible values:

```text
H, D, A
```

## Project Structure

```text
.
├── README.md
├── main.ipynb
├── requirements.txt
├── data/
│   └── dataset.csv
├── preprocessing/
│   ├── feature_engineering.py
│   └── load_data.py
├── bayesian_network/
│   ├── structure.py
│   ├── parameter_learning.py
│   └── inference.py
├── models/
│   ├── naive_bayes.py
│   └── logistic_regression.py
├── uq/
│   ├── calibration.py
│   └── conformal.py
├── evaluation/
│   ├── metrics.py
│   └── plots.py
├── decision/
│   ├── utility.py
│   └── reject_option.py
├── optimization/
│   └── bayesian_optimization.py
└── report/
    └── IAP_Relatorio.pdf
```

## Methodology

The project is divided into four main parts.

### 1. Bayesian Networks

The Bayesian Network component models relationships between discretized football variables and the final match result.

This part includes:

* manual structure definition based on domain knowledge;
* analysis of conditional dependencies;
* parameter learning;
* probabilistic inference queries.

Example inference questions:

* What is the probability of a home win given that the home team has good recent form and is the odds favourite?
* How does the probability of a draw change when both teams have average form?
* What is the most likely result given the head-to-head dominance?

### 2. Probabilistic Classification and Uncertainty Quantification

The project trains probabilistic classifiers to predict match results.

Models include:

* Naive Bayes
* Logistic Regression

Uncertainty quantification techniques include:

* probability calibration;
* reliability diagrams;
* Brier Score;
* Log Loss;
* Conformal Prediction.

### 3. Optimization

Bayesian Optimization is used to tune model hyperparameters and improve probabilistic performance.

This part is implemented in:

```text
optimization/bayesian_optimization.py
```

### 4. Utility and Decision-Making

The project also evaluates the usefulness of model predictions by comparing predicted probabilities with betting odds.

This includes:

* utility-based decision analysis;
* identification of cases where the model disagrees with the odds;
* Reject Option strategy for uncertain predictions.

The Reject Option allows the system to abstain from making a prediction when uncertainty is too high.

## Technologies

* Python
* pandas
* NumPy
* scikit-learn
* pgmpy
* scikit-optimize
* matplotlib
* networkx
* Jupyter Notebook

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/catarinarabuge/probabilistic-football-forecasting.git
cd probabilistic-football-forecasting
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

## How to Run

Open the main notebook:

```text
main.ipynb
```

The notebook runs the full project workflow, including:

1. loading the dataset;
2. preprocessing and feature engineering;
3. building the Bayesian Network;
4. learning parameters;
5. running probabilistic inference;
6. training probabilistic classifiers;
7. evaluating calibration and uncertainty;
8. applying conformal prediction;
9. optimizing model hyperparameters;
10. analysing utility and reject option strategies.

## Evaluation

The project evaluates probabilistic predictions using metrics and methods such as:

* Accuracy
* Brier Score
* Log Loss
* Reliability Diagrams
* Conformal Prediction coverage
* Utility-based comparison with odds

The focus is not only on predictive performance, but also on uncertainty, calibration and decision-making quality.

## Academic Context

**Course:** Probabilistic Artificial Intelligence
**Degree:** Bachelor's Degree in Data Engineering and Data Science
**University:** University of Coimbra / FCTUC
**Academic Year:** 2024/2025

## What I Learned

This project helped develop skills in:

* probabilistic modelling;
* Bayesian Networks;
* conditional independence and inference;
* probabilistic classification;
* uncertainty quantification;
* calibration analysis;
* conformal prediction;
* Bayesian Optimization;
* utility-based decision-making;
* interpreting model predictions under uncertainty.

## Public Repository Note

This repository is a public portfolio version of an academic project. Local environment folders, cache files, notebook checkpoints and machine-specific files are not included.

## Status

Academic project completed.
