# fashion-mnist-knn-implementation
### A Complete Reference Implementation
**Course**: Machine Learning / Data Mining / Pattern Recognition

**Topic**: Implementing k-Nearest Neighbors (KNN) from Scratch on Fashion-MNIST

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Dataset](https://img.shields.io/badge/Dataset-Fashion%20MNIST-brightgreen)](https://github.com/zalandoresearch/fashion-mnist)

## Overview
This repository contains a **complete, clean, and well-documented solution** to the “Classifying Fashion-MNIST Images Using KNN”.

It is designed as a **reference implementation** that demonstrates best practices in:
- Thorough data exploration and visualization of image data  
- Proper data splitting (train / validation / test) and leakage-free preprocessing  
- **Full from-scratch implementation** of the k-Nearest Neighbors classifier (no scikit-learn KNN)  
- Distance metrics (Euclidean, Manhattan), weighted voting, tie handling  
- Dimensionality reduction with PCA (preserving specified variance) + Min-Max normalization  
- Hyperparameter tuning (k, distance metric, PCA variance ratio) using validation set  
- Comprehensive model evaluation (accuracy, confusion matrix, precision/recall/F1 per class)  
- Insightful visualizations (t-SNE 3D scatter, class distribution, sample images, performance curves)

Perfect for students learning instance-based learning & computer vision basics, instructors looking for a high-quality sample solution, or professionals showcasing algorithmic depth and clean ML engineering in their portfolio.

## What This Project Covers
| Section                  | Implemented Tasks                                                                                  |
|--------------------------|----------------------------------------------------------------------------------------------------|
| 1. Data Exploration      | • Image representation & pixel value range<br>• Class label mapping<br>• Random sample grid per class<br>• Class distribution bar plot<br>• t-SNE 3D visualization (100 samples/class) + separability discussion |
| 2. Data Preparation      | • Stratified 70/15/15 train/val/test split<br>• Leakage-free Min-Max normalization (fit on train only)<br>• PCA dimensionality reduction (variance-preserving, fit on train only)<br>• Modular preprocessing function |
| 3. KNN from Scratch      | • Custom KNN class with configurable k, distance metric (L1/L2), weights (uniform/distance)<br>• Efficient distance computation & nearest neighbor search<br>• Prediction with tie-breaking logic<br>• No dependency on scikit-learn KNN |
| 4. Hyperparameter Tuning | • Grid/random search over k, distance metric, PCA variance ratio<br>• Validation-set-driven selection<br>• Other experiments (weighted voting impact, distance metric comparison) |
| 5. Evaluation            | • Final model evaluation on held-out test set<br>• Accuracy, macro/micro-averaged metrics<br>• Per-class precision/recall/F1<br>• Confusion matrix visualization |

## Repository Structure
```text
fashion-mnist-knn-from-scratch/
├── code.ipynb                     # Main Project
├── requirements.txt               # Minimal dependencies
└── README.md                      # You're reading it!
```
## Key Insights Discovered
- Pixel values in Fashion-MNIST range from 0 to 255 (8-bit grayscale)
- Classes are perfectly balanced (7,000 images each)
- Based on t-SNE, it can be observed that there is significant overlap between the Sneaker and Sandal classes, as well as between the T-shirt/top and Shirt classes. In contrast, the Trouser class is well-separated compared to other classes. Additionally, several classes related to footwear are also well-separated from the class related to shirts, which is due to the clear visual differences between these categories.
- It can be stated that a higher variance_ratio parameter has consistently been accompanied by an increase in model accuracy. This is because the dataset undergoes less dimensionality reduction. For example, the model with variance_ratio=0.80 retains only 24 dimensions, whereas with variance_ratio=0.95, it retains 188 dimensions.
- It can be observed that increasing the K parameter up to a certain point can enhance accuracy, while further increases beyond that point can even lead to a decrease in model performance. For example, the model's accuracy showed an improving trend up to K=5 when the dataset was reduced with variance_ratio=0.95, up to K=7 when reduced with variance_ratio=0.90, up to K=9 when reduced with variance_ratio=0.85, and up to K=11 when reduced with variance_ratio=0.80. It is worth noting that K=11 was the maximum value examined in this scenario, and it is possible that this improving trend would have been broken with higher K values. In a way, a relationship is observed between that specific K value—referred to as the maximum effective K threshold for improving model accuracy—and the variance_ratio.
- The highest model accuracy was achieved in the run with variance_ratio=0.95, where the dataset had 188 dimensions and K=5. Conversely, the lowest model accuracy occurred in the run with variance_ratio=0.80, where the dataset had 24 dimensions and K=1. It should be noted that using variance_ratio=0.99, which was not examined in this study, could potentially yield even higher accuracy; however, this would essentially mean no dimensionality reduction has been performed. In scenarios where accuracy is the sole priority, one might indeed consider forgoing dimensionality reduction altogether.
- In summary, while we have reached a definitive conclusion regarding the variance_ratio parameter, we cannot yet specify an optimal value for the K parameter. Perhaps in future investigations, we will be able to provide a conclusive finding for this parameter as well.
- Regarding the change in normalization method from Min-Max to Z-Score, one of the most notable results was the difference in the dimensions of the new datasets after PCA reduction. This occurred because the data fed for dimensionality reduction was normalized using a different method, leading to different reduction outcomes. However, it was observed that changing the normalization method did not result in a significant difference in model accuracy.
- It was effectively concluded that changing the distance calculation algorithm from Euclidean (L2) to Manhattan distance (L1) led to an increase in model accuracy.
- It can be asserted that the change in the voting mechanism from distance-weighted voting to Simple Majority Voting has led to a reduction in model accuracy.
- Best test accuracy achieved with tuned parameters typically lies in the 86–88% range (depending on PCA cutoff)

## Requirements
```bash
pip install -r requirements.txt
```
Libraries used: numpy, pandas, matplotlib, seaborn, scikit-learn (only for data loading, PCA, t-SNE & metrics)

## How to Run
```bash
git clone https://github.com/sepassetayesh/fashion-mnist-knn-implementation.git
cd fashion-mnist-knn-implementation
pip install -r requirements.txt
jupyter lab code.ipynb # jupyter notebook code.ipynb (run with Jupyter Notebook Classic)
```

## Author
**Sepas Setayesh**  
Machine Learning Instructor & Practitioner

Feel free to use it as a learning resource, template for your own assignments, or strong portfolio piece.

⭐ If you find this helpful — especially the from-scratch KNN implementation — please give it a star!
Feedback and contributions are always welcome!

“Implementing KNN from scratch on Fashion-MNIST teaches far more than using scikit-learn ever could — distance metrics, curse of dimensionality, PCA impact, and the real meaning of ‘nearest’ become tangible.”