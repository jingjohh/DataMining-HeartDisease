# Heart Disease Data Mining Framework

**IT160IU — Data Mining | Fall 2026**

A Java-based Data Mining Framework developed using the Weka API for heart disease classification, model improvement, evaluation, and comparison.

## Project Overview

The framework integrates the following stages:

- Data preprocessing and preparation
- Classification using five machine learning algorithms
- Feature selection and class weighting
- Stratified 10-fold cross-validation
- Model performance comparison
- Model selection and final hold-out evaluation
- Model serialization and automated testing

## Technologies

- Java 17
- Apache Maven
- Weka 3.8.7
- JUnit 5
- Git and GitHub

## Classification Algorithms

The framework supports five Weka-based classifiers:

1. J48 Decision Tree
2. OneR
3. Random Forest
4. Naive Bayes
5. SimpleLogistic

## Installation

Clone the repository:

`git clone https://github.com/jingjohh/DataMining-HeartDisease.git`

`cd DataMining-HeartDisease`

Build and run automated tests:

`mvn clean test`

## Running the Framework

**Run cross-validation and model selection:**

`mvn exec:java -Dexec.mainClass=heartdisease.Main`

The default input dataset is:

`data/processed/heart_disease.arff`

**Run with final test evaluation:**

`mvn exec:java -Dexec.mainClass=heartdisease.Main -Dexec.args="--final-test"`

**Specify a custom dataset:**

`mvn exec:java -Dexec.mainClass=heartdisease.Main -Dexec.args="--data path/to/dataset.arff"`

**Specify separate training and test files:**

`mvn exec:java -Dexec.mainClass=heartdisease.Main -Dexec.args="--train path/to/train.arff --test path/to/test.arff --final-test"`

Both CSV and ARFF input files are supported. Absolute and relative paths may be used.

## Evaluation Protocol

The default dataset contains 10,000 instances with a binary target variable, `Heart Disease Status`.

The framework uses:

- 80% training data and 20% test data
- Random seed: 42
- Stratified 10-fold cross-validation on the training partition
- 60 integrated model configurations
- 55 baseline-versus-improvement comparisons

Reported evaluation metrics include Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix, and training/prediction runtime.

Model selection uses Balanced Accuracy, excluding configurations that predict only one class.

## Experimental Results

The selected configuration was:

**Naive Bayes + Information Gain Top 10 + YesWeight = 4**

Final test results:

| Metric | Value |
|---|---:|
| Accuracy | 49.65% |
| Precision (Yes) | 0.1956 |
| Recall (Yes) | 0.4875 |
| F1-score (Yes) | 0.2792 |
| Balanced Accuracy | 0.4931 |
| ROC-AUC | 0.4906 |

**Important:** The classification performance remains close to chance-level discrimination. The dataset exhibits weak observed predictor-target relationships, and earlier experiments accessed the same test partition. These limitations should be considered when interpreting the results. The framework is an academic implementation, not a validated clinical prediction system.

## Generated Outputs

**Evaluation results**

- `results/step4_model_comparison.csv`
- `results/step4_cv_runtime.csv`

**Serialized models**

- `models/NaiveBayes_InfoGain_Top_10_YesWeight_4.model`
- Baseline and other experiment artifacts

**Automated tests**

- `ModelEvaluatorTest.java`
- `ModelComparatorTest.java`

## Dataset Source

Heart Disease Dataset — Kaggle

https://www.kaggle.com/datasets/oktayrdeki/heart-disease

## Repository

https://github.com/jingjohh/DataMining-HeartDisease
