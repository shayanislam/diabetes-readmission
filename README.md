Diabetes Hospital Readmission Prediction

Machine learning classifiers that predict whether a diabetes patient will be readmitted to the hospital within 30 days of discharge, built with Python and scikit-learn.

Note: This is a fork of a group class project for CS 178 (Machine Learning) at UC Irvine, completed in June 2025 by team A1C Analysts: Don Nguyen, Hrishik Kandula, and Shayan Islam. The original repository was created by Hrishik Kandula: https://github.com/hrishik-kandula/COMPSCI_178_Final_Project

Overview

Hospital readmissions are costly and often a sign that a patient's care could have been improved. Using the Diabetes 130-US Hospitals dataset, we compared four classification methods (k-Nearest Neighbors, Logistic Regression, Neural Networks, and Random Forest) on the task of flagging patients who return within 30 days.

Data
Dataset: Diabetes 130-US Hospitals
Size: over 100,000 patient records and 47 features (101,766 rows before cleaning, 98,053 after)
Target: binary label, where readmission within 30 days is 1 (urgent) and no readmission or readmission after 30 days is 0 (non-urgent)
Class imbalance: only about 11% of the test set is in the positive class
Methods

Preprocessing

Removed features with more than 30% missing values, then dropped the remaining rows with missing values
One-hot encoded categorical features and standardized numerical features with StandardScaler
Converted the original three-label target (NO, >30, <30) to a binary target
Stratified 60/20/20 train, validation, and test split
Selected the top 20 features using SelectKBest with ANOVA F-values (f_classif)

Models and tuning

k-Nearest Neighbors, Logistic Regression, Neural Network (MLPClassifier), and Random Forest
Hyperparameters tuned with RandomizedSearchCV (2-fold cross-validation)
Primary metric: macro F1 score, chosen to put weight on the minority class
