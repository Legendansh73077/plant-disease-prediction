import os
import datetime
import pandas as pd
import numpy as np
import cv2
import tensorflow as tf
from typing import Tuple, Optional, Dict, Any

# ==========================================
# REPORTLAB PDF GENERATOR IMPORT
# ==========================================
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

# ==========================================
# TRANSLATION DICTIONARY (English & Hindi)
# ==========================================
UI_TRANSLATIONS = {
    "en": {
        "title": "AI Plant Disease Detection",
        "subtitle": "Protect your crops with deep learning analytics",
        "home": "Home",
        "detect": "Disease Detection",
        "dataset": "Dataset Info",
        "performance": "Model Performance",
        "about": "About Project",
        "developer": "Developer Profile",
        "settings": "Settings",
        "upload_btn": "Drag and drop or click to upload leaf image",
        "webcam_btn": "Take a Photo with Webcam",
        "predict_btn": "Diagnose Leaf Health",
        "reset_btn": "Clear & Reset",
        "history_title": "Recent Prediction History",
        "clear_history": "Clear History",
        "download_pdf": "Download Detailed PDF Report",
        "download_csv": "Download History CSV",
        "status_healthy": "Healthy",
        "status_diseased": "Diseased",
        "confidence": "Prediction Confidence",
        "details_title": "Detailed Agronomic Report",
        "scientific_name": "Scientific Name",
        "symptoms": "Symptoms",
        "causes": "Root Causes",
        "organic_remedies": "Organic Remedies",
        "chemical_remedies": "Chemical Treatments",
        "pesticides": "Recommended Pesticides",
        "fertilizer": "Fertilizer Recommendation",
        "irrigation": "Irrigation Guidance",
        "crop_rotation": "Crop Rotation Tips",
        "weather": "Favorable Weather",
        "harvest": "Harvest Advice",
        "gradcam_title": "Explainable AI (Grad-CAM Activation)",
        "gradcam_desc": "The red regions indicate where the neural network focused its attention to make this prediction.",
        "gpu_detected": "GPU Acceleration Detected!",
        "cpu_mode": "Running on CPU (Fallback Mode)",
        "lang_select": "Select Language / भाषा चुनें",
        "theme_select": "Toggle Theme Mode",
        "dark_mode": "Dark Mode",
        "light_mode": "Light Mode",
        "processing": "Analyzing image leaf tissue..."
    },
    "hi": {
        "title": "एआई पौधा रोग पहचान प्रणाली",
        "subtitle": "डीप लर्निंग एनालिटिक्स के साथ अपनी फसलों की रक्षा करें",
        "home": "मुख्य पृष्ठ",
        "detect": "रोग का पता लगाएं",
        "dataset": "डेटासेट की जानकारी",
        "performance": "मॉडल प्रदर्शन",
        "about": "परियोजना के बारे में",
        "developer": "डेवलपर प्रोफाइल",
        "settings": "सेटिंग्स",
        "upload_btn": "पत्ती की छवि अपलोड करने के लिए खींचें और छोड़ें या क्लिक करें",
        "webcam_btn": "वेबकैम से फोटो लें",
        "predict_btn": "पत्ती के स्वास्थ्य की जांच करें",
        "reset_btn": "रीसेट करें",
        "history_title": "हालिया विश्लेषण इतिहास",
        "clear_history": "इतिहास हटाएं",
        "download_pdf": "विस्तृत पीडीएफ रिपोर्ट डाउनलोड करें",
        "download_csv": "इतिहास सीएसवी डाउनलोड करें",
        "status_healthy": "स्वस्थ",
        "status_diseased": "रोगग्रस्त",
        "confidence": "भरोसा स्तर (सटीकता)",
        "details_title": "विस्तृत कृषि विज्ञान रिपोर्ट",
        "scientific_name": "वैज्ञानिक नाम",
        "symptoms": "लक्षण",
        "causes": "मुख्य कारण",
        "organic_remedies": "जैविक उपचार",
        "chemical_remedies": "रासायनिक उपचार",
        "pesticides": "अनुशंसित कीटनाशक",
        "fertilizer": "उर्वरक सिफारिश",
        "irrigation": "सिंचाई मार्गदर्शन",
        "crop_rotation": "फसल चक्र सुझाव",
        "weather": "अनुकूल मौसम",
        "harvest": "कटाई सलाह",
        "gradcam_title": "व्याख्यात्मक एआई (Grad-CAM)",
        "gradcam_desc": "लाल रंग के क्षेत्र दर्शाते हैं कि न्यूरल नेटवर्क ने इस बीमारी का पता लगाने के लिए पत्ती के किस हिस्से पर ध्यान केंद्रित किया।",
        "gpu_detected": "जीपीयू त्वरण सक्रिय है!",
        "cpu_mode": "सीपीयू पर चल रहा है (फ़ालबैक मोड)",
        "lang_select": "भाषा चुनें / Select Language",
        "theme_select": "थीम मोड बदलें",
        "dark_mode": "डार्क मोड",
        "light_mode": "लाइट मोड",
        "processing": "पत्ती के ऊतकों का विश्लेषण किया जा रहा है..."
    }
}

def translate(key: str, lang: str = "en") -> str:
    """Returns translation for UI text elements."""
    return UI_TRANSLATIONS.get(lang, UI_TRANSLATIONS["en"]).get(key, key)

# ==========================================
# GRAD-CAM VISUALIZATION
# ==========================================
def get_gradcam_heatmap(
    model: tf.keras.Model, 
    img_array: np.ndarray, 
    class_index: Optional[int] = None, 
    last_conv_layer_name: Optional[str] = None
) -> np.ndarray:
    """
    Generates a Grad-CAM heatmap for a given image.
    
    Args:
        model: Trained Keras/TensorFlow model.
        img_array: Preprocessed image batch of shape (1, 224, 224, 3).
        class_index: Target class index. If None, uses top predicted class.
        last_conv_layer_name: Name of the last convolutional layer.
        
    Returns:
        A 2D numpy array heatmap normalized to [0, 1].
    """
    # 1. Dynamically locate the last Conv2D layer if not provided
    if last_conv_layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break
                
    if last_conv_layer_name is None:
        raise ValueError("The model does not contain any Conv2D layer.")

    # 2. Rebuild a functional sub-model dynamically using the layers of the loaded model
    # to avoid the Keras 3 sequential graph tracing error
    inputs = tf.keras.Input(shape=img_array.shape[1:])
    x = inputs
    conv_output = None
    
    for layer in model.layers:
        x = layer(x)
        if layer.name == last_conv_layer_name:
            conv_output = x
            
    grad_model = tf.keras.models.Model(inputs=inputs, outputs=[conv_output, x])

    # 3. Record operations during forward pass to compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if class_index is None:
            class_index = tf.argmax(predictions[0])
        # Score for class_index
        loss = predictions[:, class_index]

    # 4. Compute gradient of the score w.r.t. last conv feature maps
    grads = tape.gradient(loss, conv_outputs)

    # 5. Compute channel-wise average of gradients (global average pooling)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # 6. Weight active feature maps by channel importances
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # 7. Apply ReLU (zero out negative gradients) and normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
        
    return heatmap.numpy()

def overlay_heatmap(
    img_array: np.ndarray, 
    heatmap: np.ndarray, 
    alpha: float = 0.5, 
    colormap: int = cv2.COLORMAP_JET
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies a colormap to a heatmap and overlays it onto the original image.
    
    Args:
        img_array: Input preprocessed image (1, 224, 224, 3) or (224, 224, 3) normalized.
        heatmap: 2D activation map from get_gradcam_heatmap.
        alpha: Transparency factor for overlay (0 = only image, 1 = only heatmap).
        colormap: OpenCV color map code.
        
    Returns:
        A tuple of (superimposed_img, colored_heatmap) as uint8 RGB images.
    """
    # Normalize original image to 0-255 uint8 format
    img = img_array.copy()
    if len(img.shape) == 4:
        img = img[0]
        
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    else:
        img = img.astype(np.uint8)

    # Resize heatmap to match original image dimensions
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Scale heatmap to [0, 255] and apply colormap
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
    
    # Convert OpenCV BGR colormap to RGB
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
    
    # Superimpose heatmap and original image
    superimposed_img = cv2.addWeighted(img, 1.0 - alpha, colored_heatmap, alpha, 0)
    
    return superimposed_img, colored_heatmap

# ==========================================
# PREDICTION HISTORY LOGGING
# ==========================================
HISTORY_FILE = "prediction_history.csv"

def log_prediction(
    image_name: str, 
    plant_name: str, 
    disease_name: str, 
    status: str, 
    confidence: float
) -> None:
    """Appends a prediction entry to the CSV history log file."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_data = pd.DataFrame([{
        "Timestamp": timestamp,
        "Image Name": image_name,
        "Plant Name": plant_name,
        "Disease Name": disease_name,
        "Status": status,
        "Confidence (%)": round(confidence * 100, 2)
    }])
    
    if os.path.exists(HISTORY_FILE):
        try:
            df = pd.read_csv(HISTORY_FILE)
            df = pd.concat([df, new_data], ignore_index=True)
            df.to_csv(HISTORY_FILE, index=False)
        except Exception:
            new_data.to_csv(HISTORY_FILE, index=False)
    else:
        new_data.to_csv(HISTORY_FILE, index=False)

def get_prediction_history() -> pd.DataFrame:
    """Loads prediction history from CSV, or returns empty DataFrame."""
    if os.path.exists(HISTORY_FILE):
        try:
            return pd.read_csv(HISTORY_FILE)
        except Exception:
            return pd.DataFrame(columns=["Timestamp", "Image Name", "Plant Name", "Disease Name", "Status", "Confidence (%)"])
    return pd.DataFrame(columns=["Timestamp", "Image Name", "Plant Name", "Disease Name", "Status", "Confidence (%)"])

def clear_prediction_history() -> None:
    """Deletes the prediction history file."""
    if os.path.exists(HISTORY_FILE):
        try:
            os.remove(HISTORY_FILE)
        except Exception:
            pass

# ==========================================
# REPORTLAB PDF GENERATOR
# ==========================================
def generate_pdf_report(info: Dict[str, Any], confidence: float, output_path: str) -> bool:
    """
    Generates a structured PDF report containing agronomic diagnoses and remedies.
    
    Args:
        info: Dictionary of crop disease information from disease_info.py.
        confidence: Prediction score (0.0 to 1.0).
        output_path: Path where the PDF should be written.
        
    Returns:
        True if generation was successful, False otherwise.
    """
    if not REPORTLAB_AVAILABLE:
        return False
        
    try:
        doc = SimpleDocTemplate(output_path, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
        story = []
        
        # Color palettes
        primary_color = colors.HexColor("#2E7D32")
        text_color = colors.HexColor("#2C3E50")
        accent_color = colors.HexColor("#D84315") if info['status'] == "Diseased" else colors.HexColor("#2E7D32")
        
        # Typography styles
        styles = getSampleStyleSheet()
        
        title_style = ParagraphStyle(
            'ReportTitle',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=24,
            leading=28,
            textColor=primary_color,
            spaceAfter=10
        )
        
        meta_style = ParagraphStyle(
            'ReportMeta',
            parent=styles['Normal'],
            fontName='Helvetica-Oblique',
            fontSize=10,
            textColor=colors.gray,
            spaceAfter=15
        )
        
        section_style = ParagraphStyle(
            'ReportSection',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=14,
            leading=18,
            textColor=primary_color,
            spaceBefore=12,
            spaceAfter=6
        )
        
        body_style = ParagraphStyle(
            'ReportBody',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            leading=14,
            textColor=text_color
        )
        
        bold_lbl_style = ParagraphStyle(
            'BoldLabel',
            parent=body_style,
            fontName='Helvetica-Bold'
        )

        # Header Section
        story.append(Paragraph("AI Plant Disease Diagnostic Report", title_style))
        story.append(Paragraph(f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Powered by Deep Learning CNN", meta_style))
        story.append(Spacer(1, 10))
        
        # Diagnosis Summary Table
        diagnosis_data = [
            [Paragraph("Crop Name", bold_lbl_style), Paragraph(info["plant"], body_style)],
            [Paragraph("Condition / Diagnosis", bold_lbl_style), Paragraph(info["disease"], body_style)],
            [Paragraph("Scientific Name", bold_lbl_style), Paragraph(info["scientific_name"], body_style)],
            [Paragraph("Health Status", bold_lbl_style), Paragraph(info["status"], ParagraphStyle('StatusStyle', parent=body_style, fontName='Helvetica-Bold', textColor=accent_color))],
            [Paragraph("Prediction Confidence", bold_lbl_style), Paragraph(f"{confidence*100:.2f}%", body_style)],
        ]
        
        t = Table(diagnosis_data, colWidths=[150, 350])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F1F8E9")),
            ('TEXTCOLOR', (0,0), (-1,-1), text_color),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('PADDING', (0,0), (-1,-1), 8),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#C5E1A5")),
        ]))
        story.append(t)
        story.append(Spacer(1, 15))
        
        # Details & Symptoms Section
        story.append(Paragraph("Disease Description & Etiology", section_style))
        story.append(Paragraph(info["description"], body_style))
        story.append(Spacer(1, 8))
        
        # Details Table
        details_data = [
            [Paragraph("Clinical Symptoms", bold_lbl_style), Paragraph(info["symptoms"], body_style)],
            [Paragraph("Root Causes", bold_lbl_style), Paragraph(info["causes"], body_style)],
        ]
        t_details = Table(details_data, colWidths=[150, 350])
        t_details.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
            ('PADDING', (0,0), (-1,-1), 8),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E0E0E0")),
        ]))
        story.append(t_details)
        story.append(Spacer(1, 15))
        
        # Actionable Recommendations Section
        story.append(Paragraph("Treatment & Agronomic Management", section_style))
        
        recomm_data = [
            [Paragraph("Organic Control Remedies", bold_lbl_style), Paragraph(info["organic_remedies"], body_style)],
            [Paragraph("Chemical Control Solutions", bold_lbl_style), Paragraph(info["chemical_remedies"], body_style)],
            [Paragraph("Target Pesticides/Fungicides", bold_lbl_style), Paragraph(info["pesticides"], body_style)],
            [Paragraph("Watering / Irrigation Adjustments", bold_lbl_style), Paragraph(info["irrigation"], body_style)],
            [Paragraph("Nutrition / Fertilizer Advice", bold_lbl_style), Paragraph(info["fertilizer"], body_style)],
            [Paragraph("Crop Rotation & Preventions", bold_lbl_style), Paragraph(info["crop_rotation"], body_style)],
            [Paragraph("Favorable Weather Conditions", bold_lbl_style), Paragraph(info["weather"], body_style)],
        ]
        
        t_recomm = Table(recomm_data, colWidths=[180, 320])
        t_recomm.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (0,-1), colors.HexColor("#E8F5E9")),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
            ('PADDING', (0,0), (-1,-1), 6),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#A5D6A7")),
        ]))
        story.append(t_recomm)
        
        # Build Document
        doc.build(story)
        return True
    except Exception as e:
        print(f"Failed to generate PDF report: {e}")
        return False

# ==========================================
# GPU ACCELERATION CHECK
# ==========================================
def get_hardware_diagnostics() -> Dict[str, Any]:
    """Retrieves diagnostic info about GPU / CPU device capabilities."""
    gpus = tf.config.list_physical_devices('GPU')
    gpu_available = len(gpus) > 0
    
    device_details = {
        "gpu_available": gpu_available,
        "gpu_count": len(gpus),
        "gpu_names": [],
        "tf_version": tf.__version__,
        "backend": "GPU" if gpu_available else "CPU"
    }
    
    if gpu_available:
        try:
            for gpu in gpus:
                # Add names of devices
                device_details["gpu_names"].append(gpu.name)
        except Exception:
            device_details["gpu_names"].append("Generic CUDA Compatible GPU")
            
    return device_details
