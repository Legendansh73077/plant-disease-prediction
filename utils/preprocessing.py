import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from typing import Tuple, Any

def load_and_preprocess_image(image_path: str, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Loads an image from path, converts to RGB, resizes to target_size,
    and normalizes pixel values to [0, 1].
    
    Args:
        image_path: Path to the image file.
        target_size: Desired image dimensions (height, width).
        
    Returns:
        Preprocessed image as a numpy array with shape (1, height, width, 3).
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at: {image_path}")
        
    # Read image using OpenCV
    # We use cv2 because it is specified in requirements and is highly robust
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image (unsupported or corrupted format): {image_path}")
        
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize image
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    
    # Normalize pixels to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    # Add batch dimension: (1, 224, 224, 3)
    img = np.expand_dims(img, axis=0)
    
    return img

def get_data_generators(
    dataset_dir: str, 
    target_size: Tuple[int, int] = (224, 224), 
    batch_size: int = 32, 
    val_split: float = 0.2
) -> Tuple[Any, Any]:
    """
    Creates Keras training and validation data generators with data augmentation.
    
    Args:
        dataset_dir: Root folder containing subdirectories of classes.
        target_size: Target dimensions for training.
        batch_size: Training batch size.
        val_split: Ratio of validation split (0.0 to 1.0).
        
    Returns:
        A tuple of (train_generator, validation_generator).
    """
    if not os.path.exists(dataset_dir) or len(os.listdir(dataset_dir)) == 0:
        raise FileNotFoundError(f"Dataset directory '{dataset_dir}' is empty or does not exist.")

    # Define augmentation parameters for training generator
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        width_shift_range=0.1,
        height_shift_range=0.1,
        brightness_range=[0.8, 1.2],
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest',
        validation_split=val_split
    )

    # Validation generator only performs normalization rescaling
    validation_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=val_split
    )

    print("Loading training dataset...")
    train_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42
    )

    print("Loading validation dataset...")
    validation_generator = validation_datagen.flow_from_directory(
        dataset_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=42
    )

    return train_generator, validation_generator
