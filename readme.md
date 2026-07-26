# Human Activity Recognition (KNN)

A machine learning pipeline that classifies human physical activities — walking, sitting, standing, laying, walking upstairs, walking downstairs — from smartphone accelerometer and gyroscope data, using a K-Nearest Neighbors (KNN) classifier.

Built for the Robotic System and Programming coursework, BS Robotics and Intelligent Systems, Bahria University Karachi Campus, under Engr. Shahrukh Ahmed Sheikh.

## Author

Muhammad Umer — 02-239232-023

## Overview

Human Activity Recognition (HAR) is widely used in wearable computing, fitness tracking, elderly care, and rehabilitation monitoring. This project builds a full pipeline: load sensor data, select and scale relevant features, train a KNN classifier, evaluate its accuracy, and visualize both the data and the model's behavior.

## Dataset

Source: [Human Activity Recognition dataset on Kaggle](https://www.kaggle.com/datasets/erenaktas/human-activity-recognition)

Download `train.csv` from the link above and place it in a `data/` folder before running the code.

**Selected features** (12 total, from accelerometer and gyroscope signals):
- Mean Accelerometer: `tBodyAcc-mean()-X`, `Y`, `Z`
- Mean Gyroscope: `tBodyGyro-mean()-X`, `Y`, `Z`
- Standard Deviation of Accelerometer: `tBodyAcc-std()-X`, `Y`, `Z`
- Standard Deviation of Gyroscope: `tBodyGyro-std()-X`, `Y`, `Z`

Target variable: `Activity` (e.g. `WALKING`, `SITTING`, `STANDING`, `LAYING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`)

## Methodology

1. **Train-test split** — 80/20, stratified to preserve class balance
2. **Feature scaling** — `StandardScaler` applied so all features contribute equally
3. **Model training** — `KNeighborsClassifier` with `k=3`
4. **Evaluation** — accuracy measured on the held-out test set
5. **User input prediction** — a new 12-value observation is scaled with the same fitted scaler and classified
6. **Visualization** — PCA projects the 12-dimensional feature space into 2D for plotting, and a bar chart shows class distribution to check for imbalance

## Repository structure

```
code/
  har_knn.py              Main script — training, evaluation, and visualization
docs/
  HAR_Report.pdf          Full project report
results/
  pca_projection.png      2D PCA projection of training data + user input
  class_distribution.png  Bar chart of samples per activity class
```

Note: the dataset (`train.csv`) is not included in this repository — see the Dataset section above for the download link. Place it in a local `data/` folder before running the script.

## Getting started

1. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib scikit-learn
   ```
2. Download `train.csv` from the [Kaggle dataset link](https://www.kaggle.com/datasets/erenaktas/human-activity-recognition) and place it in a `data/` folder in the project root.
3. Run the script:
   ```bash
   cd code
   python har_knn.py
   ```

## Results

- **Test set accuracy:** 0.7749830047586675 (~77.5%)
- **Sample prediction:** a new input observation was correctly classified as `WALKING_DOWNSTAIRS`
- **PCA visualization** showed clear separability between activity classes, with stationary activities (standing, sitting, laying) clustering distinctly from dynamic ones (walking variants)
- **Class distribution** was reasonably balanced across all six activities, reducing the risk of model bias

## Conclusion

The KNN-based classifier performed effectively on this dataset, achieving strong accuracy with a relatively simple model. The PCA visualization confirmed that the selected features meaningfully separate different activity types, and the balanced class distribution supported reliable evaluation.

## Future work

- Explore other classifiers (SVM, Random Forest) for comparison
- Hyperparameter tuning via `GridSearchCV`
- Extend to raw time-series signal data rather than pre-extracted features
- Deploy as a real-time mobile or embedded HAR system

## References

- [Human Activity Recognition dataset — Kaggle](https://www.kaggle.com/datasets/erenaktas/human-activity-recognition)
