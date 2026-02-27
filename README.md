# CNN-Based Image Classification (PyTorch)

## Overview
This project implements a Convolutional Neural Network (CNN) for handwritten digit classification using the MNIST dataset. The objective was to study optimization behavior and generalization performance under different hyperparameter configurations.

---

## Model Architecture
The implemented architecture consists of:

- Two Convolutional layers (Conv2D)
- Batch Normalization
- ReLU activation
- MaxPooling layers
- Fully Connected classifier
- Dropout regularization

The model was implemented using PyTorch with a modular training and evaluation pipeline.

---

## Training Configuration
- Optimizer: Adam
- Loss Function: CrossEntropyLoss
- Batch Size: 64
- Epochs: 8
- Learning Rates Tested: 0.01, 0.001, 0.0001
- Device: Apple MPS (Metal acceleration)

---

## Experimental Analysis

To analyze convergence dynamics, experiments were conducted using different learning rates.

| Learning Rate | Test Accuracy |
|---------------|--------------|
| 0.01          | 99.00%       |
| 0.001         | 99.23%       |
| 0.0001        | 99.12%       |

### Observations
- Higher learning rates led to faster parameter updates but slightly increased final training loss.
- Moderate learning rate (0.001) achieved the best balance between convergence stability and generalization.
- Very small learning rate resulted in smoother training but slower convergence within limited epochs.

The model demonstrated robustness across moderate variations in learning rate.

---

## Project Structure



---

## How to Run

Train the model:

```bash
python train.py --lr 0.001


python evaluate.py 0.001