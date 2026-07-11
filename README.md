# AI Plant Disease Detection using Deep Learning (CNN)

An intelligent, production-ready crop health diagnostic web application. Built with TensorFlow/Keras and Streamlit, this tool classifies plant leaf diseases across 35 categories, offering organic/chemical treatments, fertilizer adjustments, and watering tips. It features **Explainable AI (Grad-CAM)** to highlight leaf infection zones and generates downloadable PDF reports.

---

## 🌟 Key Features

* **Sub-second Diagnostic Inference**: Instantly detects disease type, host crop, and health status from uploaded files or live webcams.
* **Explainable AI (Grad-CAM)**: Generates gradient activation heatmaps to highlight exactly where the model is looking, creating visual credibility.
* **Actionable Treatment Plans**: Displays symptoms, causes, organic home remedies, specific chemical fungicides, target pesticides, soil nutrition, irrigation rules, weather affinity, and harvest advice.
* **Tractable PDF Reports**: Compiles all diagnostic details, confidence meters, and treatment guides into a beautifully formatted, printable PDF.
* **Ledger History Log**: Persists prediction records locally in a CSV file, allowing users to search, display, and export history datasets.
* **Multilingual UI**: Instantly toggles UI text between English and Hindi.
* **Auto Demo Mode (Instant Run)**: If the PlantVillage dataset is not found locally, the training pipeline automatically generates stylized leaf-like synthetic images for all 35 classes, compiles, and trains the model so the app is instantly usable for evaluation.

---

## 📂 Project Structure

```
Plant_Disease_Detection/
├── .streamlit/
│      config.toml            # App theme styling & navigation override
├── app.py                     # Main navigation router & controller
├── train.py                   # Custom CNN training script (includes synthetic data mode)
├── predict.py                 # Standalone/module prediction script
├── requirements.txt           # Core Python dependencies list
├── README.md                  # Comprehensive project documentation
├── model/
│      cnn_model.h5            # Saved weights of the best trained model
│      class_names.json        # Class mapping JSON indices to strings
│      history.pkl             # Serialized training logs dictionary
├── dataset/                   # PlantVillage raw dataset folder
├── utils/
│      preprocessing.py        # Loading, resizing, and ImageDataGenerator maps
│      helper.py               # Custom Grad-CAM, ReportLab PDF, and CSV logger
│      disease_info.py         # 35-class agronomic remedies dictionary
├── assets/
│      logo.png                # App logo
│      banner.jpg              # Home page hero banner
├── pages/
│      Home.py                 # Home/overview section
│      Prediction.py           # Diagnose upload panel, Grad-CAM, PDF report
│      Dataset.py              # Visual dataset specs & searchable encyclopedia
│      Performance.py          # Loss curves, Confusion matrix, ROC, Class reports
│      About.py                # Mathematical and technical layers explained
│      Developer.py            # Developer profile & connection buttons
│      Settings.py             # Language controls, History CSV manager, GPU diagnostics
└── notebooks/
       Training.ipynb          # Step-by-step researcher Jupyter notebook
```

---

## ⚙️ Setup & Installation

### Step 1: Clone and Create Virtual Environment
Open your terminal (PowerShell for Windows, Bash for Linux/macOS) in the project workspace directory and run:

```bash
# Create a virtual environment
python -m venv venv

# Activate on Windows (PowerShell)
venv\Scripts\activate

# Activate on Linux/macOS
source venv/bin/activate
```

### Step 2: Install Dependencies
Install all required libraries including TensorFlow, OpenCV, Plotly, Streamlit, and ReportLab:

```bash
pip install -r requirements.txt
```

### Step 3: Dataset Placement
Download the [PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) and extract the folder into the `dataset/` directory. The folders should look like:
`dataset/Apple___Apple_scab/`, `dataset/Tomato___healthy/`, etc.

*Note: If you do not have the dataset downloaded yet, proceed directly to Step 4. The system will automatically build a synthetic dataset to train on so the app runs instantly.*

### Step 4: Train the CNN Classifier
Train the neural network to output the weights and evaluation graphs:

```bash
python train.py
```

This generates:
* `model/cnn_model.h5`
* `model/class_names.json`
* `model/history.pkl`
* Training plots (Confusion matrix, ROC curves, loss/accuracy curves)

### Step 5: Launch the Streamlit Web Application
Run the frontend server:

```bash
streamlit run app.py
```

The browser should open automatically to `http://localhost:8501`.

---

## 🔬 Standalone Command Line Prediction

You can run predictions on images directly from the command line without opening the web browser:

```bash
python predict.py "path_to_leaf_image.jpg"
```

The script will print a structured JSON summary containing the predicted class, confidence percentage, class index, and list of raw output layer probabilities.

---

## 🛡️ Security & Performance Features

* **File Verification**: Sanitizes uploads, restricting them to valid JPEG, JPG, and PNG images.
* **Size Enforcement**: Rejects uploads larger than 10MB to prevent memory bloat.
* **Cached Inference**: Uses Streamlit's `@st.cache_resource` for the neural network and classification labels, achieving sub-second diagnostic processing.
* **Auto-Hardware Diagnostics**: Dynamically detects CUDA-enabled GPUs or DirectML acceleration, automatically falling back to CPU cores without crash alerts.
