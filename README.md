# Chest X-ray Classification Using a Convolutional Neural Network

A deep learning project developed as part of the MSc Data Science programme at the University of Southern Denmark (SDU).

## Project Overview

This project focuses on binary classification of chest X-ray images using a custom Convolutional Neural Network (CNN) implemented in PyTorch.

The objective was to develop a model capable of distinguishing between chest X-ray images of healthy children and children with pneumonia, while achieving high classification accuracy with a small and computationally efficient architecture.

The project was completed as part of the **Deep Learning Summer Course – Summer 2026**.

## Project Objectives

The main objectives were to:

- Develop a custom CNN architecture without using pretrained networks.
- Apply image preprocessing and data augmentation.
- Achieve more than 95% accuracy on the test dataset.
- Minimize model complexity and the number of trainable parameters.
- Visualize training performance and learned features.

## Dataset

The dataset consists of chest X-ray images of children aged 1–5 years from the **Guangzhou Women and Children's Medical Center**.

The original dataset contains:
- 1,100 images of healthy children (Normal).
- 1,100 images of children with pneumonia (Pneumonia).

The dataset was provided through the course materials on SDU's ItsLearning platform.

The images were organized into three subsets:

- Training
- Validation
- Testing

Each subset contains two classes: `normal` and `pneumonia`.

**Note:** The dataset is not included in this repository. The original images were provided for the course assignment. Please refer to the original dataset source and its applicable terms before redistributing the data.

## Model Architecture

The project uses a custom CNN developed by Group 8.

The architecture consists of:

1. A convolutional layer with 4 output channels.
2. A ReLU activation function.
3. A max-pooling layer.
4. A flattening operation.
5. A fully connected output layer with 2 classes.

**Model specifications:**

| Specification | Value |
|---|---:|
| Input image size | 64 × 64 |
| Input channels | 1 (grayscale) |
| Output classes | 2 |
| Trainable parameters | 3,570 |
| Optimizer | Adam |
| Learning rate | 0.0005 |
| Batch size | 32 |
| Maximum epochs | 50 |
| Loss function | Cross-Entropy Loss |
| Early stopping patience | 10 |

No pretrained networks were used.

## Training and Evaluation

Images were converted to grayscale and resized to 64 × 64 pixels.

Random rotation was applied during training as a data augmentation technique. Validation and test images were evaluated without random augmentation.

The model was trained using the Adam optimizer and Cross-Entropy Loss. Early stopping based on validation loss was used to reduce unnecessary training and limit overfitting.

The final model was evaluated on the held-out test dataset.

## Results

The model achieved the following performance on the test dataset:

| Metric | Result |
|---|---:|
| Test accuracy | **96.68%** |
| ROC AUC | **0.9922** |
| Precision – Normal | 98.14% |
| Recall – Normal | 95.18% |
| F1-score – Normal | 96.64% |
| Precision – Pneumonia | 95.29% |
| Recall – Pneumonia | 98.18% |
| F1-score – Pneumonia | 96.72% |

The model correctly classified 320 out of 331 test images.

### Confusion Matrix

<!-- Replace the filename below with the actual confusion matrix filename. -->

![Confusion Matrix](results/figures/confusion_matrix.png)

## Visualizations

The project includes visualizations to examine both model performance and internal CNN representations.

### Training Performance

<!-- Replace the filename below with the actual training plot filename. -->

![Training and Validation Performance](results/figures/training_evaluation.png)

### Learned Filters

<!-- Replace the filename below with the actual filter visualization filename. -->

![CNN Filters](results/figures/learned_filters_best_model.png)

### Feature Maps

<!-- Replace the filename below with the actual feature map filename. -->

![Feature Maps](results/figures/feature_maps_best_model.png)

## Repository Structure

```text
chest-xray-classification/
│
├── chest_xray_cnn.py
├── README.md
├── requirements.txt
├── .gitignore
│
└── results/
    └── figures/
```

## Installation and Usage

### Requirements

Python and the packages listed in `requirements.txt` are required.

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Dataset Setup

The script expects the dataset to be organized as follows:

```text
data/
└── split_data/
    ├── training/
    │   ├── normal/
    │   └── pneumonia/
    ├── validation/
    │   ├── normal/
    │   └── pneumonia/
    └── testing/
        ├── normal/
        └── pneumonia/
```

The dataset must be obtained separately and placed in the expected directory structure.

### Run the Project

Run the main script:

```bash
python chest_xray_cnn.py
```

The script trains the model, evaluates its performance on the test dataset, and generates visualizations in the `results/` directory.

## Limitations

This project was developed for educational purposes as part of a university course.

The model was evaluated on a specific dataset of pediatric chest X-ray images. Its performance should not be assumed to generalize to other populations, hospitals, imaging equipment, or clinical settings.

The model is not intended for clinical use or medical diagnosis.

## Contributors

This project was developed collaboratively by Group 8. All group members contributed equally to the development of the code, model architecture, and project work.

- Emil Kleist Nielsen
- Kasper H. Larsen
- Katarina S. Pedersen
- Nellie P. Eller

## Course

**Deep Learning Summer Course – Summer 2026**  
MSc Data Science  
University of Southern Denmark (SDU)
