Moving MNIST Video Prediction using 3D CNN

Project Overview

This project uses a 3D Convolutional Neural Network (3D CNN) to predict future video frames from the Moving MNIST dataset.

The model takes the first 10 frames of a video sequence as input and predicts the next 10 frames.

Dataset

- Dataset: Moving MNIST
- Source: TensorFlow Datasets (TFDS)
- Total Sequences: 10,000
- Frames per Sequence: 20
- Image Size: 64 × 64
- Channels: 1 (Grayscale)

The dataset is automatically loaded using TensorFlow Datasets.

Technologies Used

- Python
- TensorFlow
- Keras
- TensorFlow Datasets
- NumPy
- Matplotlib

Model Architecture

The project uses the following 3D CNN layers:

1. Conv3D
2. MaxPooling3D
3. Conv3D
4. Conv3D
5. UpSampling3D
6. Conv3D (Output Layer)

Model Workflow

1. Load the Moving MNIST dataset.
2. Preprocess video sequences.
3. Use the first 10 frames as input.
4. Use the next 10 frames as target output.
5. Build the 3D CNN model.
6. Train the model.
7. Evaluate model performance.
8. Predict future video frames.
9. Save the trained model.

Installation

Install the required libraries:

pip install tensorflow tensorflow-datasets numpy matplotlib

Run the Project

python cnn_3d.py

The dataset will be automatically downloaded when required.

Output

The project generates:

- Training Loss Graph
- Validation Loss Graph
- Actual Future Video Frame
- Predicted Future Video Frame
- Trained Model ("CNN_3D_Model.keras")

Model Saving

The trained model is saved as:

CNN_3D_Model.keras

Learning Objectives

- Understanding 3D Convolutional Neural Networks.
- Working with video sequence data.
- Learning spatial and temporal feature extraction.
- Understanding video frame prediction.
- Implementing deep learning using TensorFlow and Keras.

Author

Created as a Deep Learning project to explore 3D CNN architectures and video prediction.

License

This project is intended for educational and learning purposes.