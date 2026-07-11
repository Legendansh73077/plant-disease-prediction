import os
import sys
import json
import numpy as np
import tensorflow as tf
from typing import Tuple, Dict, Any, Optional
from utils.preprocessing import load_and_preprocess_image

# ==========================================
# MODEL & CLASS LOADER UTILITIES
# ==========================================
DEFAULT_MODEL_PATH = "model/cnn_model.h5"
DEFAULT_CLASSES_PATH = "model/class_names.json"

def load_prediction_model(model_path: str = DEFAULT_MODEL_PATH) -> tf.keras.Model:
    """Loads the compiled H5 model from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            f"Please run 'python train.py' first to train and save the model."
        )
    # Load model. We load using standard Keras API.
    # GPU configurations are automatically handled by TensorFlow.
    return tf.keras.models.load_model(model_path)

def load_class_names(json_path: str = DEFAULT_CLASSES_PATH) -> Dict[int, str]:
    """Loads the class name to index mapping and returns index to class name mapping."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"Class mapping JSON not found at '{json_path}'. "
            f"Please run training to generate it."
        )
    with open(json_path, "r") as f:
        class_indices = json.load(f)
    
    # Invert the dictionary from {name: index} to {index: name}
    index_to_class = {v: k for k, v in class_indices.items()}
    return index_to_class

# ==========================================
# PREDICTION CORE FUNCTION
# ==========================================
def predict_leaf_disease(
    image_path: str,
    model: Optional[tf.keras.Model] = None,
    index_to_class: Optional[Dict[int, str]] = None,
    model_path: str = DEFAULT_MODEL_PATH,
    classes_path: str = DEFAULT_CLASSES_PATH
) -> Dict[str, Any]:
    """
    Predicts plant disease from leaf image path.
    
    Args:
        image_path: Absolute path to the leaf image.
        model: Pre-loaded Keras model. If None, loads from model_path.
        index_to_class: Pre-loaded class mapping. If None, loads from classes_path.
        model_path: Fallback path to model.
        classes_path: Fallback path to classes.
        
    Returns:
        Dictionary containing prediction results: class name, confidence, and class index.
    """
    # 1. Load model and mapping if not provided
    if model is None:
        model = load_prediction_model(model_path)
    if index_to_class is None:
        index_to_class = load_class_names(classes_path)
        
    # 2. Preprocess input image (scales to 224x224 and normalizes to [0, 1])
    img_array = load_and_preprocess_image(image_path, target_size=(224, 224))
    
    # 3. Perform forward pass inference
    predictions = model.predict(img_array, verbose=0)
    
    # 4. Extract class index and confidence score
    predicted_index = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][predicted_index])
    predicted_class = index_to_class[predicted_index]
    
    return {
        "class_name": predicted_class,
        "confidence": confidence,
        "class_index": predicted_index,
        "probabilities": [float(p) for p in predictions[0]]
    }

# ==========================================
# STANDALONE CLI RUNNER
# ==========================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_leaf_image>")
        sys.exit(1)
        
    img_path = sys.argv[1]
    
    try:
        print(f"Analyzing leaf image: '{img_path}'...")
        results = predict_leaf_disease(img_path)
        
        # Display prediction results formatted as clean JSON
        print("\n=== PREDICTION RESULTS ===")
        print(json.dumps(results, indent=4))
        print("==========================")
        
    except Exception as e:
        print(f"Error during prediction: {e}", file=sys.stderr)
        sys.exit(1)
