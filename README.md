# 👕 FashionVision AI
### Deep Learning Based Fashion Image Classification

FashionVision AI is a deep learning project that classifies fashion images into 10 different clothing categories using Artificial Neural Networks (ANN) and Convolutional Neural Networks (CNN).

The project includes model training, image preprocessing, prediction analysis, and an interactive web application built with Streamlit.

---

## 🚀 Project Overview

FashionVision AI explores how deep learning models can recognize and classify clothing images.

Users can upload a fashion image or capture one using a camera and receive predictions from trained ANN and CNN models.

### Key Features

- **Dual Model Support:** Choose between ANN and CNN.
- **Image Upload:** Upload JPG, JPEG, and PNG images.
- **Camera Input:** Capture images directly from the application.
- **Image Preprocessing:** Convert images into 28×28 grayscale format.
- **Image Classification:** Predict one of 10 fashion categories.
- **Confidence Score:** Display prediction confidence.
- **Top 3 Predictions:** Show the three most likely categories.
- **Probability Visualization:** Visualize class probabilities.
- **Download Processed Image:** Download the preprocessed model input.
- **Interactive Dashboard:** Explore predictions through a Streamlit interface.

---

## 🧠 Deep Learning Models

This project uses two different neural network architectures.

### 1. Artificial Neural Network (ANN)

ANN uses fully connected layers to learn patterns from flattened image data.

**Characteristics:**
- Uses dense layers.
- Processes flattened image pixels.
- Learns relationships between input features.
- Serves as a baseline classification model.

### 2. Convolutional Neural Network (CNN)

CNN is designed to extract spatial features from images.

**Characteristics:**
- Uses convolutional layers.
- Extracts image features automatically.
- Learns spatial patterns.
- Suitable for image classification tasks.

---

## 👕 Fashion Categories

The models classify images into 10 Fashion-MNIST categories.

| Label | Category |
|---|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

---

## 🖥️ Application Screenshots

### 1. Dashboard

![FashionVision AI Dashboard](screenshots/Dashboard.png)

### 2. Model Prediction

![FashionVision AI Prediction](screenshots/model_prediction.png)

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| TensorFlow | Deep Learning Framework |
| Keras | Model Development |
| NumPy | Numerical Computation |
| Pandas | Data Analysis |
| Pillow (PIL) | Image Processing |
| Streamlit | Interactive Web Application |
| Matplotlib | Data Visualization |

---

## 📁 Project Structure

```text
Image-Classification-with-Deep-Learning-and-CNNs/
│
├── models/
│   ├── fashion_mnist_ann.keras
│   └── fashion_mnist_cnn.keras
│
├── screenshot/
│   ├── Dashboard.png
│   └── model_prediction.png
│
├── app.py
├── image_classification.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation & Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/raisul-dev/Image-Classification-with-Deep-Learning-and-CNNs.git
```

### Step 2: Navigate to the Project

```bash
cd Image-Classification-with-Deep-Learning-and-CNNs
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser:

```text
http://localhost:8501
```

---

## 🔬 Image Processing Pipeline

The application follows these preprocessing steps:

1. Load the uploaded image.
2. Convert the image into grayscale.
3. Resize the image while maintaining its aspect ratio.
4. Place the image on a 28×28 canvas.
5. Normalize pixel values between 0 and 1.
6. Pass the processed image into the selected model.
7. Generate classification probabilities.
8. Display the prediction results.

---

## ⚠️ Important Limitations

The current ANN and CNN models are trained on the Fashion-MNIST dataset.

Fashion-MNIST contains 28×28 grayscale images with 10 predefined categories.

Although the application includes experimental preprocessing for real-world photographs, the current models are not specifically trained for general real-world product images.

Therefore:

- Predictions on real-world photographs may be inaccurate.
- Background and lighting differences can affect predictions.
- The model cannot reliably identify categories outside Fashion-MNIST.
- A high confidence score does not guarantee a correct prediction.

**Future development:** Integrating a real-world clothing dataset and transfer learning architecture such as MobileNetV2.

---

## 🚀 Future Improvements

- [ ] Train a real-world fashion classification model.
- [ ] Integrate MobileNetV2 using transfer learning.
- [ ] Improve image preprocessing and background removal.
- [ ] Add ANN vs CNN performance comparison.
- [ ] Add prediction history.
- [ ] Implement model evaluation metrics.
- [ ] Deploy the application online.
- [ ] Improve real-world image classification accuracy.

---

## 🎯 Learning Outcomes

Through this project, I explored:

- Artificial Neural Networks.
- Convolutional Neural Networks.
- Image preprocessing.
- Fashion-MNIST dataset.
- Model training and prediction.
- Deep learning model integration.
- Interactive application development using Streamlit.

---

## 👨‍💻 Author

**MD Raisul Islam**

AI/ML Learner | Computer Science Student

- GitHub: [raisul-dev](https://github.com/raisul-labs/)
- LinkedIn: [Connect with me](https://www.linkedin.com/in/raisul-labs/)

---

⭐ If you find this project interesting, consider giving it a star!

**Built with Python, TensorFlow, Keras & Streamlit.**
