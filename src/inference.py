"""
TrashSortAI — Inference Engine
================================
Loads the trained Keras model and provides prediction functionality.
Uses a singleton pattern to ensure the model is loaded only once.
"""

import numpy as np
import os
import logging

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.preprocessing import preprocess_image_from_base64, preprocess_image_from_pil

logger = logging.getLogger(__name__)


class WasteClassifier:
    """
    Singleton waste classification engine.
    Loads the trained MobileNetV2-based model and provides
    prediction methods with confidence scores.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.model = None
        self.is_loaded = False
        self.model_info = {}
        self._load_model()

    def _load_model(self):
        """Load the trained model from disk."""
        if not os.path.exists(config.MODEL_PATH):
            logger.warning(
                f"Model not found at {config.MODEL_PATH}. "
                "Please run train.py first to train the model."
            )
            self.is_loaded = False
            return

        try:
            import tensorflow as tf

            logger.info(f"Loading model from {config.MODEL_PATH}...")
            self.model = tf.keras.models.load_model(config.MODEL_PATH)
            self.is_loaded = True

            # Store model info
            self.model_info = {
                "input_shape": str(self.model.input_shape),
                "output_shape": str(self.model.output_shape),
                "parameters": int(self.model.count_params()),
                "categories": config.CATEGORIES,
            }
            logger.info(
                f"Model loaded successfully. "
                f"Parameters: {self.model_info['parameters']:,}"
            )
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.is_loaded = False

    def predict(self, base64_image):
        """
        Classify a waste image from base64 string.
        
        Args:
            base64_image: Base64-encoded image string
            
        Returns:
            dict with prediction results:
                - category: predicted category name
                - confidence: confidence score (0-1)
                - all_scores: dict of all category scores
                - subcategories: list of possible subcategories
                - above_threshold: whether confidence exceeds threshold
        """
        if not self.is_loaded:
            return {
                "error": "Model not loaded. Please train the model first.",
                "category": None,
                "confidence": 0,
            }

        try:
            # Preprocess image
            preprocessed, original_image = preprocess_image_from_base64(base64_image)

            # Run inference
            predictions = self.model.predict(preprocessed, verbose=0)
            scores = predictions[0]

            # Get top prediction
            top_idx = int(np.argmax(scores))
            category = config.CATEGORIES[top_idx]
            confidence = float(scores[top_idx])

            # Build all scores dict
            all_scores = {
                config.CATEGORIES[i]: float(scores[i])
                for i in range(len(config.CATEGORIES))
            }

            # Get subcategories and metadata
            subcategories = config.SUBCATEGORIES.get(category, [])
            meta = config.CATEGORY_META.get(category, {})

            result = {
                "category": category,
                "confidence": round(confidence, 4),
                "all_scores": {k: round(v, 4) for k, v in all_scores.items()},
                "subcategories": subcategories,
                "above_threshold": confidence >= config.CONFIDENCE_THRESHOLD,
                "color": meta.get("color", "#FFFFFF"),
                "icon": meta.get("icon", "❓"),
                "description": meta.get("description", ""),
            }

            logger.info(
                f"Prediction: {category} ({confidence:.2%}) | "
                f"Threshold: {'PASS' if result['above_threshold'] else 'FAIL'}"
            )

            return result

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return {
                "error": str(e),
                "category": None,
                "confidence": 0,
            }

    def predict_from_pil(self, pil_image):
        """
        Classify a waste image from a PIL Image object.
        
        Args:
            pil_image: PIL.Image object
            
        Returns:
            dict with prediction results (same format as predict())
        """
        if not self.is_loaded:
            return {
                "error": "Model not loaded. Please train the model first.",
                "category": None,
                "confidence": 0,
            }

        try:
            preprocessed = preprocess_image_from_pil(pil_image)
            predictions = self.model.predict(preprocessed, verbose=0)
            scores = predictions[0]

            top_idx = int(np.argmax(scores))
            category = config.CATEGORIES[top_idx]
            confidence = float(scores[top_idx])

            all_scores = {
                config.CATEGORIES[i]: float(scores[i])
                for i in range(len(config.CATEGORIES))
            }

            subcategories = config.SUBCATEGORIES.get(category, [])
            meta = config.CATEGORY_META.get(category, {})

            return {
                "category": category,
                "confidence": round(confidence, 4),
                "all_scores": {k: round(v, 4) for k, v in all_scores.items()},
                "subcategories": subcategories,
                "above_threshold": confidence >= config.CONFIDENCE_THRESHOLD,
                "color": meta.get("color", "#FFFFFF"),
                "icon": meta.get("icon", "❓"),
                "description": meta.get("description", ""),
            }

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return {"error": str(e), "category": None, "confidence": 0}

    def get_status(self):
        """Return current model status and info."""
        return {
            "loaded": self.is_loaded,
            "model_path": config.MODEL_PATH,
            "model_exists": os.path.exists(config.MODEL_PATH),
            "info": self.model_info if self.is_loaded else {},
            "categories": config.CATEGORIES,
            "confidence_threshold": config.CONFIDENCE_THRESHOLD,
        }
