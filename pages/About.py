import streamlit as st

st.title("ℹ️ About the Project")
st.markdown("---")

# ---------------------------------------------
# Core Technologies
# ---------------------------------------------
st.subheader("🧬 Core Technological Foundation")
st.markdown("""
This application is powered by modern **Deep Learning (DL)**, a specialized subset of Machine Learning that models high-level abstractions in data using neural architectures.

* **Convolutional Neural Networks (CNN)**: The premier architecture for Computer Vision (CV). Unlike traditional algorithms that require manual feature extraction (e.g., color histograms, edge-detection filters), a CNN *learns* spatial hierarchies of features automatically, ranging from low-level edges and textures in early layers to high-level structures like leaf shapes and necrotic spots in later layers.
* **TensorFlow & Keras**: TensorFlow acts as the core mathematical backend (handling tensor multiplication, autograd calculations on GPU/CPU), while Keras provides the high-level API to assemble convolutional layers, pooling nodes, and dense classification networks.
* **OpenCV (Open Source Computer Vision Library)**: Used for high-efficiency image operations: loading raw pixel buffers, converting BGR camera outputs to normalized RGB arrays, resizing, and rendering overlay heatmaps.
""")

# ---------------------------------------------
# CNN Layers Explained
# ---------------------------------------------
st.subheader("🧱 Anatomy of our CNN Classifier")
st.markdown("""
Our custom CNN follows a layered structure designed specifically to prevent overfitting while maximizing texture capture:

1. **Input Layer**: Receives leaf images resized to $224 \times 224 \times 3$ (RGB).
2. **Convolutional Layers (Conv2D)**: Apply sliding kernel filters (matrix dot products) across the image to extract local feature maps. 
3. **Rectified Linear Unit (ReLU)**: Adds non-linearity ($f(x) = \max(0, x)$), enabling the model to learn complex, non-linear boundaries.
4. **Batch Normalization (BatchNorm)**: Standardizes activations at each mini-batch, accelerating convergence and stabilizing training gradients.
5. **Max Pooling (MaxPooling2D)**: Reduces spatial dimensions (height/width) of feature maps by picking the maximum value in a window. This provides translation invariance and reduces computational load.
6. **Dropout Layers**: Randomly deactivates a fraction of neurons during training (e.g. 25-50%), forcing the network to learn redundant representations and preventing overfitting.
7. **Dense (Fully Connected) & Softmax Layers**: Flatten the final 2D feature maps into a 1D vector and classify them. The **Softmax** activation outputs a probability distribution summing to 1.0 across all 35 disease classes.
""")

# ---------------------------------------------
# Diagnostic Pipeline Diagram
# ---------------------------------------------
st.subheader("🔄 Diagnostic Workflow Pipeline")
st.markdown("""
Below is the sequence of events that occurs when a crop leaf is scanned:

```
[ User Input ]
      │ (Uploads file or snaps webcam photo)
      ▼
[ Image Preprocessing ]
      │ (Converts BGR to RGB, resizes to 224x224, scales pixels [0, 1])
      ▼
[ CNN Forward Inference ]
      │ (Calculates multi-class probabilities using cnn_model.h5)
      ▼
[ Disease Knowledge Match ]
      │ (Fetches remedies, pesticide advice, and irrigation recommendations)
      ▼
[ Interactive UI Report ]
      │ (Displays confidence meter, charts, badges, and agronomic tables)
      ▼
[ PDF Report Export ]
      (Generates a printable PDF report for farm records)
```
""")

# ---------------------------------------------
# Future Improvements
# ---------------------------------------------
st.subheader("🚀 Planned Enhancements")
st.markdown("""
* **Transfer Learning Integration**: Support state-of-the-art architectures like ResNet50V2 or EfficientNetB0 as selectable backends for comparative accuracy.
* **Geotagging**: Log GPS coordinates of scanned leaves to create a spatial heatmap of disease outbreaks across districts.
* **Autonomous Scouting**: Interface with agricultural drone APIs to feed canopy images directly to the classifier.
""")
