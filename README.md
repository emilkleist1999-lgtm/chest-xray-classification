Chest X-ray Classification using CNN

Project Overview

This project explores the use of a Convolutional Neural Network (CNN) to classify chest X-ray images into two categories: Normal and Pneumonia.

The project was developed as part of a group project during the MSc Data Science programme at the University of Southern Denmark (SDU).

Model

The project uses a custom CNN architecture implemented in PyTorch.

Goal: To get a test accuracy of at least 95%, with the lowest amount of parameters.

Input images: 64 × 64 pixels

Input channels: 1 (grayscale)

Output classes: Normal and Pneumonia

Optimizer: Adam

Loss function: Cross-Entropy Loss

Early stopping based on validation loss

Results

The model achieved the following results on the test dataset:

Accuracy

96.68%

ROC AUC

0.9922

Precision (Pneumonia)

95.29%

Recall (Pneumonia)

98.18%

F1-score (Pneumonia)

96.72%

Visualizations

Training curves, confusion matrix, CNN filters and feature maps are available in the results/figures/ folder.

Project Structure

chest_xray_cnn.py: Main script for training, evaluation and visualization.

requirements.txt: Python dependencies.

results/figures/: Generated visualizations.

Installation

Install the required dependencies:

pip install -r requirements.txt

Dataset

The script expects a dataset organized into training, validation and testing folders, each containing normal and pneumonia subfolders.

The dataset is not included in this repository. Add the dataset source and its license information here before publishing.

Running the Project

Set the XRAY_DATA environment variable to the location of the split dataset, or use the default path data/split_data.

Run the script:

python chest_xray_cnn.py

Limitations

This project is an educational machine learning project and is not intended for clinical use or medical diagnosis.