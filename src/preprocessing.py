"""
TrashSortAI — Image Preprocessing Module
==========================================
Consistent image preprocessing for both training and inference.
Uses MobileNetV2's preprocessing function for optimal results.
"""

import numpy as np
from PIL import Image
import io
import base64

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def preprocess_image_from_pil(pil_image):
    """
    Preprocess a PIL Image for model inference.
    
    Args:
        pil_image: PIL.Image object
        
    Returns:
        numpy array of shape (1, 224, 224, 3) ready for model input
    """
    # Convert to RGB if necessary (handles RGBA, grayscale, etc.)
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # Resize to model input size using high-quality resampling
    pil_image = pil_image.resize(config.IMG_SIZE, Image.Resampling.LANCZOS)

    # Convert to numpy array
    img_array = np.array(pil_image, dtype=np.float32)

    # Apply MobileNetV2 preprocessing: scale pixels to [-1, 1]
    img_array = (img_array / 127.5) - 1.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


def preprocess_image_from_base64(base64_string):
    """
    Preprocess a base64-encoded image for model inference.
    
    Args:
        base64_string: Base64-encoded image string (may include data URI prefix)
        
    Returns:
        tuple: (preprocessed numpy array, original PIL.Image)
    """
    # Strip data URI prefix if present
    if "," in base64_string:
        base64_string = base64_string.split(",", 1)[1]

    # Decode base64 to bytes
    image_bytes = base64.b64decode(base64_string)

    # Open as PIL Image
    pil_image = Image.open(io.BytesIO(image_bytes))

    # Preprocess for model
    preprocessed = preprocess_image_from_pil(pil_image)

    return preprocessed, pil_image


def preprocess_image_from_bytes(image_bytes):
    """
    Preprocess raw image bytes for model inference.
    
    Args:
        image_bytes: Raw image bytes
        
    Returns:
        tuple: (preprocessed numpy array, original PIL.Image)
    """
    pil_image = Image.open(io.BytesIO(image_bytes))
    preprocessed = preprocess_image_from_pil(pil_image)
    return preprocessed, pil_image


def preprocess_image_from_path(image_path):
    """
    Preprocess an image file from disk for model inference.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        tuple: (preprocessed numpy array, original PIL.Image)
    """
    pil_image = Image.open(image_path)
    preprocessed = preprocess_image_from_pil(pil_image)
    return preprocessed, pil_image


def image_to_base64(pil_image, format="JPEG", quality=85):
    """
    Convert a PIL Image to a base64-encoded string.
    
    Args:
        pil_image: PIL.Image object
        format: Image format (JPEG, PNG)
        quality: JPEG quality (1-100)
        
    Returns:
        Base64-encoded string with data URI prefix
    """
    if pil_image.mode == "RGBA" and format == "JPEG":
        pil_image = pil_image.convert("RGB")

    buffer = io.BytesIO()
    pil_image.save(buffer, format=format, quality=quality)
    buffer.seek(0)

    b64_string = base64.b64encode(buffer.read()).decode("utf-8")
    mime_type = f"image/{format.lower()}"

    return f"data:{mime_type};base64,{b64_string}"


def create_thumbnail(pil_image, size=(150, 150)):
    """
    Create a thumbnail of an image.
    
    Args:
        pil_image: PIL.Image object
        size: Thumbnail size tuple
        
    Returns:
        PIL.Image thumbnail
    """
    thumbnail = pil_image.copy()
    thumbnail.thumbnail(size, Image.Resampling.LANCZOS)
    return thumbnail
