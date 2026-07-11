import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import roc_curve, auc
from utils.preprocessing import get_data_generators

# ==========================================
# CONSTANTS & SETUP
# ==========================================
DATASET_DIR = "dataset"
MODEL_DIR = "model"
TARGET_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15  # For real dataset (early stopping will trigger). In synthetic mode, we run fewer epochs.

CLASS_NAMES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry___Powdery_mildew", "Cherry___healthy",
    "Corn___Cercospora_leaf_spot", "Corn___Common_rust", "Corn___Northern_Leaf_Blight", "Corn___healthy",
    "Grape___Black_rot", "Grape___Esca", "Grape___Leaf_blight", "Grape___healthy",
    "Orange___Haunglongbing", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper___Bacterial_spot", "Pepper___healthy", "Potato___Early_blight", "Potato___Late_blight",
    "Potato___healthy", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites", "Tomato___Target_Spot", "Tomato___Mosaic_virus",
    "Tomato___YellowLeafCurlVirus", "Tomato___healthy", "Background___non_leaf"
]

# Create model output directory
os.makedirs(MODEL_DIR, exist_ok=True)

# ==========================================
# SYNTHETIC DATASET GENERATOR (DEMO MODE)
# ==========================================
def check_or_generate_dataset():
    """Checks if dataset exists. If not, generates synthetic leaf images for development."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    # Check if there are directories inside dataset
    subdirs = [d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))]
    
    if len(subdirs) > 0:
        print(f"Dataset folders found. Proceeding with actual dataset: {len(subdirs)} classes.")
        return
        
    print("WARNING: PlantVillage dataset folders not found inside 'dataset/'.")
    print("Generating stylized synthetic leaf dataset for immediate runnable demo...")
    
    for class_name in CLASS_NAMES:
        class_folder = os.path.join(DATASET_DIR, class_name)
        os.makedirs(class_folder, exist_ok=True)
        
        # Generate 10 images per class (8 training, 2 validation)
        for i in range(10):
            img = np.zeros((224, 224, 3), dtype=np.uint8)
            
            if class_name == "Background___non_leaf":
                # Draw random background patterns representing other objects
                img[:] = [210, 210, 210]  # Light gray tiles background
                # Draw grid lines
                for g in range(0, 224, 28):
                    cv2.line(img, (g, 0), (g, 224), (170, 170, 170), 1)
                    cv2.line(img, (0, g), (224, g), (170, 170, 170), 1)
                # Draw circular shapes (e.g. coffee cup or keys)
                cv2.circle(img, (70, 90), 30, (70, 70, 140), -1)
                cv2.rectangle(img, (130, 120), (190, 180), (110, 110, 110), -1)
            else:
                # Base soil background
                img[:] = [139, 115, 85]  # Brown background
                # Green leaf ellipse (center=112,112, axis=60,90)
                cv2.ellipse(img, (112, 112), (60, 90), 45, 0, 360, (34, 139, 34), -1)
                
                # Draw leaf veins
                cv2.line(img, (112, 22), (112, 202), (46, 120, 46), 2)
                cv2.line(img, (112, 70), (70, 90), (46, 120, 46), 1)
                cv2.line(img, (112, 110), (60, 130), (46, 120, 46), 1)
                cv2.line(img, (112, 150), (70, 170), (46, 120, 46), 1)
                cv2.line(img, (112, 70), (154, 90), (46, 120, 46), 1)
                cv2.line(img, (112, 110), (164, 130), (46, 120, 46), 1)
                cv2.line(img, (112, 150), (154, 170), (46, 120, 46), 1)
                
                # Inject disease patterns if not healthy
                if "healthy" not in class_name.lower():
                    np.random.seed(i + hash(class_name) % 10000)
                    num_spots = np.random.randint(6, 18)
                    for _ in range(num_spots):
                        # Keep spots inside leaf bounding box
                        x = np.random.randint(80, 144)
                        y = np.random.randint(80, 144)
                        r = np.random.randint(2, 6)
                        
                        # Custom colors representing different pathogens
                        if "rust" in class_name.lower():
                            color = (0, 69, 139)       # Rust Orange/Red (BGR)
                        elif "black" in class_name.lower() or "scab" in class_name.lower() or "rot" in class_name.lower():
                            color = (15, 15, 15)        # Fungal Black/Rot
                        elif "spot" in class_name.lower() or "blight" in class_name.lower() or "mold" in class_name.lower():
                            color = (42, 60, 90)        # Fungal Necrotic Brown
                        elif "virus" in class_name.lower() or "curl" in class_name.lower():
                            color = (30, 220, 220)      # Mosaic Yellowing (Chlorosis)
                        else:
                            color = (40, 200, 100)      # General chlorotic light green
                            
                        cv2.circle(img, (x, y), r, color, -1)
                    
            # Save synthetic image
            filename = f"synthetic_{class_name}_{i}.jpg"
            filepath = os.path.join(class_folder, filename)
            cv2.imwrite(filepath, img)
            
    print(f"Synthetic dataset generation complete: {len(CLASS_NAMES)} classes generated inside 'dataset/'.")

# ==========================================
# MODEL DEFINITION
# ==========================================
def build_model(num_classes: int) -> Sequential:
    """Defines and compiles the custom CNN architecture."""
    model = Sequential([
        Input(shape=(TARGET_SIZE[0], TARGET_SIZE[1], 3)),
        
        # Conv Block 1
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Conv Block 2
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Conv Block 3
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3),
        
        # Global Average Pooling instead of Flatten (Reduces model size from 196MB to ~1.5MB)
        GlobalAveragePooling2D(),
        
        # Dense layers
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    
    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# ==========================================
# PLOTTING FUNCTIONS
# ==========================================
def save_training_plots(history, output_dir: str):
    """Generates and saves accuracy and loss curves."""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(1, len(acc) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy', color='#2E7D32', linewidth=2)
    plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='#D84315', linewidth=2)
    plt.title('Training & Validation Accuracy', fontsize=12, fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss', color='#2E7D32', linewidth=2)
    plt.plot(epochs_range, val_loss, label='Validation Loss', color='#D84315', linewidth=2)
    plt.title('Training & Validation Loss', fontsize=12, fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=150)
    plt.close()
    print("Saved training curves plots.")

def save_evaluation_metrics(model, val_generator, class_indices, output_dir: str):
    """Calculates predictions, generates Confusion Matrix, Classification Report and ROC curves."""
    print("Evaluating model...")
    # Get true labels and names
    val_generator.reset()
    y_true = val_generator.classes
    num_samples = len(y_true)
    
    # Run predictions
    y_pred_probs = model.predict(val_generator, steps=len(val_generator))
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Get class names sorted by index
    class_labels = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]
    
    # 1. Save Classification Report as text and JSON
    report = classification_report(y_true, y_pred, target_names=class_labels, output_dict=True, zero_division=0)
    with open(os.path.join(output_dir, 'classification_report.json'), 'w') as f:
        json.dump(report, f, indent=4)
        
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    summary_metrics = {
        "weighted_accuracy": float(np.sum(y_true == y_pred) / num_samples),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1_score": float(f1)
    }
    with open(os.path.join(output_dir, 'summary_metrics.json'), 'w') as f:
        json.dump(summary_metrics, f, indent=4)

    # 2. Confusion Matrix Plot
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(15, 12))
    sns.heatmap(cm, annot=False, cmap='Greens', xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=150)
    plt.close()
    
    # 3. ROC Curve
    # Binarize labels
    lb = LabelBinarizer()
    y_true_bin = lb.fit_transform(y_true)
    
    plt.figure(figsize=(10, 8))
    # We plot Micro-average ROC and a few sample class ROC curves to avoid visual clutter
    # Compute micro-average ROC curve and ROC area
    fpr, tpr, _ = roc_curve(y_true_bin.ravel(), y_pred_probs.ravel())
    roc_auc = auc(fpr, tpr)
    
    plt.plot(fpr, tpr, label=f'Micro-average ROC curve (area = {roc_auc:.3f})',
             color='deeppink', linestyle=':', linewidth=4)
             
    # Plot top 3 classes ROC curves for illustration
    for i in range(min(3, len(class_labels))):
        fpr_i, tpr_i, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
        roc_auc_i = auc(fpr_i, tpr_i)
        plt.plot(fpr_i, tpr_i, label=f'ROC curve of class {class_labels[i]} (area = {roc_auc_i:.3f})')
        
    plt.plot([0, 1], [0, 1], 'k--', linewidth=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curve.png'), dpi=150)
    plt.close()
    
    print("Saved evaluation reports and metric plots.")

# ==========================================
# MAIN TRAINING PIPELINE
# ==========================================
def main():
    # 1. Dataset verification
    check_or_generate_dataset()
    
    # Detect if we are in synthetic demo mode to speed up training
    # Check if dataset only has synthetic filenames
    is_demo = False
    for r, d, f in os.walk(DATASET_DIR):
        for file in f:
            if "synthetic_" in file:
                is_demo = True
                break
        if is_demo:
            break
            
    training_epochs = 3 if is_demo else EPOCHS
    print(f"Detected configuration: {'Demo Mode (Synthetic Data)' if is_demo else 'Production Mode (Real Data)'}")
    print(f"Epochs allocated: {training_epochs}")

    # 2. Get Data Generators
    train_gen, val_gen = get_data_generators(
        dataset_dir=DATASET_DIR,
        target_size=TARGET_SIZE,
        batch_size=BATCH_SIZE,
        val_split=0.2
    )
    
    num_classes = train_gen.num_classes
    class_indices = train_gen.class_indices
    
    # Save class indices map to JSON
    with open(os.path.join(MODEL_DIR, "class_names.json"), "w") as f:
        json.dump(class_indices, f, indent=4)
    print(f"Saved class mappings mapping to model/class_names.json. Number of classes: {num_classes}")

    # 3. Build Model
    model = build_model(num_classes)
    model.summary()

    # 4. Configure Callbacks
    checkpoint_path = os.path.join(MODEL_DIR, "cnn_model.h5")
    
    callbacks = [
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=5 if is_demo else 10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]

    # 5. Fit Model
    print("Starting training...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=training_epochs,
        callbacks=callbacks
    )

    # 6. Save history dictionary as pickle
    with open(os.path.join(MODEL_DIR, "history.pkl"), "wb") as f:
        pickle.dump(history.history, f)
    print("Saved training history to model/history.pkl.")

    # 7. Generate graphs and reports
    save_training_plots(history, MODEL_DIR)
    save_evaluation_metrics(model, val_gen, class_indices, MODEL_DIR)
    
    print("\n==============================================")
    print("TRAINING PROCESS COMPLETED SUCCESSFULLY!")
    print(f"Outputs generated in directory: {MODEL_DIR}/")
    print("- cnn_model.h5 (Trained Model weights)")
    print("- class_names.json (Class Labels JSON map)")
    print("- history.pkl (Training history dictionary)")
    print("- training_curves.png (Accuracy and loss plots)")
    print("- confusion_matrix.png (Seaborn confusion matrix heatmap)")
    print("- roc_curve.png (Micro and Sample ROC curves)")
    print("==============================================")

if __name__ == "__main__":
    main()
