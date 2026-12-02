# Fashion MNIST Image Classification with Deep Learning

A Deep Learning project that classifies clothing images into 10 different categories using Artificial Neural Networks (ANN) and Convolutional Neural Networks (CNN).

## Project Overview

This project uses the Fashion-MNIST dataset to build and compare two deep learning models:

- Artificial Neural Network (ANN)
- Convolutional Neural Network (CNN)

The main goal is to understand how ANN and CNN perform on image classification tasks and compare their results.

## Dataset

**Fashion-MNIST Dataset**

- Training images: 60,000
- Testing images: 10,000
- Image size: 28 × 28 pixels
- Image type: Grayscale
- Number of classes: 10

### Classes

1. T-shirt/top
2. Trouser
3. Pullover
4. Dress
5. Coat
6. Sandal
7. Shirt
8. Sneaker
9. Bag
10. Ankle boot

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Models Implemented

### 1. Artificial Neural Network (ANN)

- Flatten layer
- Dense layers with ReLU activation
- Dropout layers
- Softmax output layer
- Adam optimizer

### 2. Convolutional Neural Network (CNN)

- Convolutional layers
- Batch Normalization
- Max Pooling
- Flatten layer
- Dense layer
- Dropout
- Softmax output layer

## Model Performance

| Model | Test Accuracy |
|---|---:|
| ANN | 89.29% |
| CNN | 91.50% |

CNN achieved better test accuracy than ANN on the Fashion-MNIST dataset.

## Sample Predictions

The CNN model was tested on unseen test images. The following screenshot shows actual labels, predicted labels, and prediction confidence.

![Model Predictions](screenshot/model%20prediction.png)

## Project Structure

```text
Image-Classification-with-Deep-Learning-and-CNNs/
│
├── screenshot/
│   └── model prediction.png
│
├── image_classification.ipynb
├── fashion_mnist_ann.keras
├── fashion_mnist_cnn.keras
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/raisul-labs/Image-Classification-with-Deep-Learning-and-CNNs.git
```

Go to the project directory:

```bash
cd Image-Classification-with-Deep-Learning-and-CNNs
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## How to Run

1. Open the project in Jupyter Notebook or VS Code.
2. Open `image_classification.ipynb`.
3. Run the notebook cells from beginning to end.
4. Explore data preprocessing, model training, evaluation, and predictions.

## Key Learnings

- Loading and preprocessing image datasets
- Building ANN and CNN models
- Training deep learning models
- Evaluating model performance
- Comparing ANN and CNN
- Understanding confusion matrices and classification reports
- Making predictions on unseen images

## Future Improvements

- Improve model performance.
- Perform more detailed error analysis.
- Build an interactive image classification application.
- Test the model with additional image datasets.

## Author

**MD Raisul Islam**

AI/ML Learner | Computer Science Student

