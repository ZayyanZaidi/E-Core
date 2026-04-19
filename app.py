"""
TrashSortAI — Flask Web Application
======================================
Main entry point for the web application.
Provides REST API for image classification and dataset management,
and serves the frontend interface.
"""

import os
import sys
import json
import logging
import base64
from io import BytesIO
from datetime import datetime

from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image

import config
from src.inference import WasteClassifier
from src.dataset_manager import DatasetManager
from src.preprocessing import preprocess_image_from_base64, image_to_base64

# ─── Logging Setup ────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ─── Flask App ────────────────────────────────────────────────
app = Flask(
    __name__,
    static_folder="static",
    template_folder="templates",
)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
CORS(app)

# ─── Initialize Services ─────────────────────────────────────
classifier = WasteClassifier()
dataset_manager = DatasetManager()


# ═══════════════════════════════════════════════════════════════
# PAGE ROUTES
# ═══════════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Serve the main single-page application."""
    return render_template("index.html")


# ═══════════════════════════════════════════════════════════════
# API ROUTES
# ═══════════════════════════════════════════════════════════════

@app.route("/api/classify", methods=["POST"])
def classify():
    """
    Classify a waste image.
    
    Expects JSON body:
        { "image": "<base64-encoded-image>" }
    
    Returns JSON:
        {
            "category": "Recyclable",
            "confidence": 0.9423,
            "all_scores": { ... },
            "subcategories": ["Paper", "Glass", "Plastic-Bottles"],
            "above_threshold": true,
            "color": "#1E90FF",
            "icon": "♻️",
            "description": "..."
        }
    """
    data = request.get_json()

    if not data or "image" not in data:
        return jsonify({"error": "No image provided. Send JSON with 'image' key."}), 400

    result = classifier.predict(data["image"])

    if "error" in result and result.get("category") is None:
        return jsonify(result), 503

    return jsonify(result)


@app.route("/api/save", methods=["POST"])
def save_classification():
    """
    Save a classified image to the sorted dataset.
    
    Expects JSON body:
        {
            "image": "<base64-encoded-image>",
            "category": "Recyclable",
            "confidence": 0.9423,
            "all_scores": { ... },
            "user_corrected": false,
            "original_category": null
        }
    
    Returns JSON:
        { "success": true, "path": "...", "filename": "..." }
    """
    data = request.get_json()

    if not data or "image" not in data or "category" not in data:
        return jsonify({"error": "Missing required fields: image, category"}), 400

    # Decode the image
    try:
        base64_str = data["image"]
        if "," in base64_str:
            base64_str = base64_str.split(",", 1)[1]
        image_bytes = base64.b64decode(base64_str)
        pil_image = Image.open(BytesIO(image_bytes))
    except Exception as e:
        return jsonify({"error": f"Invalid image data: {str(e)}"}), 400

    # Save to sorted dataset
    result = dataset_manager.save_image(
        pil_image=pil_image,
        category=data["category"],
        confidence=data.get("confidence", 0.0),
        all_scores=data.get("all_scores"),
        user_corrected=data.get("user_corrected", False),
        original_category=data.get("original_category"),
    )

    if "error" in result:
        return jsonify(result), 400

    return jsonify(result)


@app.route("/api/history", methods=["GET"])
def get_history():
    """
    Get recent classification history.
    
    Query params:
        limit (int): Max items to return (default: 20)
    
    Returns JSON array of history entries.
    """
    limit = request.args.get("limit", 20, type=int)
    history = dataset_manager.get_history(limit=limit)
    return jsonify(history)


@app.route("/api/stats", methods=["GET"])
def get_stats():
    """
    Get dataset statistics.
    
    Returns JSON:
        {
            "total": 150,
            "categories": {
                "Hazardous": { "count": 30, "color": "#FF4757", ... },
                ...
            }
        }
    """
    stats = dataset_manager.get_statistics()
    return jsonify(stats)


@app.route("/api/gallery/<category>", methods=["GET"])
def get_gallery(category):
    """
    Get paginated gallery for a category.
    
    Query params:
        page (int): Page number (default: 1)
        per_page (int): Items per page (default: 20)
    
    Returns JSON with gallery items and pagination info.
    """
    page = request.args.get("page", 1, type=int)
    per_page = request.args.get("per_page", 20, type=int)
    gallery = dataset_manager.get_gallery(category, page=page, per_page=per_page)

    if "error" in gallery:
        return jsonify(gallery), 400

    return jsonify(gallery)


@app.route("/api/model/status", methods=["GET"])
def model_status():
    """
    Get model status and information.
    
    Returns JSON:
        {
            "loaded": true,
            "model_path": "...",
            "info": { ... },
            "categories": ["Hazardous", ...]
        }
    """
    status = classifier.get_status()
    return jsonify(status)


@app.route("/api/categories", methods=["GET"])
def get_categories():
    """
    Get all category information with metadata.
    
    Returns JSON with category definitions, colors, icons, and subcategories.
    """
    categories = []
    for cat in config.CATEGORIES:
        meta = config.CATEGORY_META[cat]
        categories.append({
            "name": cat,
            "color": meta["color"],
            "icon": meta["icon"],
            "description": meta["description"],
            "subcategories": config.SUBCATEGORIES[cat],
        })
    return jsonify(categories)


@app.route("/api/delete", methods=["POST"])
def delete_item():
    """
    Delete an item from the sorted dataset.
    
    Expects JSON body:
        { "category": "Recyclable", "filename": "Recyclable_20240101_abc123.jpg" }
    """
    data = request.get_json()

    if not data or "category" not in data or "filename" not in data:
        return jsonify({"error": "Missing required fields: category, filename"}), 400

    result = dataset_manager.delete_item(data["category"], data["filename"])

    if "error" in result:
        return jsonify(result), 400

    return jsonify(result)


# ═══════════════════════════════════════════════════════════════
# ERROR HANDLERS
# ═══════════════════════════════════════════════════════════════

@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors."""
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(413)
def too_large(e):
    """Handle file too large errors."""
    return jsonify({"error": "Image too large. Maximum size is 16 MB."}), 413


@app.errorhandler(500)
def server_error(e):
    """Handle server errors."""
    logger.error(f"Server error: {e}")
    return jsonify({"error": "Internal server error"}), 500


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("TrashSortAI — AI-Powered Waste Classification")
    logger.info("=" * 60)
    logger.info(f"Model loaded: {classifier.is_loaded}")
    logger.info(f"Categories: {config.CATEGORIES}")
    logger.info(f"Training data: {config.TRAINING_DATA_DIR}")
    logger.info(f"Sorted output: {config.SORTED_OUTPUT_DIR}")
    logger.info(f"Server: http://localhost:{config.FLASK_PORT}")
    logger.info("=" * 60)

    if not classifier.is_loaded:
        logger.warning(
            "\n⚠️  Model not found! The classifier will not work until you train it.\n"
            "   Run: python train.py\n"
            "   (Make sure you've downloaded the dataset first)\n"
        )

    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
    )
