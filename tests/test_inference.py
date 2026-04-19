"""
TrashSortAI — Inference Unit Tests
=====================================
Tests for the WasteClassifier inference engine.
"""

import os
import sys
import pytest
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class TestConfig:
    """Test configuration values."""

    def test_categories_defined(self):
        assert len(config.CATEGORIES) == 4
        assert "Hazardous" in config.CATEGORIES
        assert "Non-Recyclable" in config.CATEGORIES
        assert "Organic" in config.CATEGORIES
        assert "Recyclable" in config.CATEGORIES

    def test_subcategories_defined(self):
        for cat in config.CATEGORIES:
            assert cat in config.SUBCATEGORIES
            assert len(config.SUBCATEGORIES[cat]) > 0

    def test_category_meta_defined(self):
        for cat in config.CATEGORIES:
            assert cat in config.CATEGORY_META
            meta = config.CATEGORY_META[cat]
            assert "color" in meta
            assert "icon" in meta
            assert "description" in meta

    def test_img_size(self):
        assert config.IMG_SIZE == (224, 224)
        assert config.IMG_CHANNELS == 3
        assert config.INPUT_SHAPE == (224, 224, 3)

    def test_directories_created(self):
        assert os.path.isdir(config.DATA_DIR)
        assert os.path.isdir(config.SORTED_OUTPUT_DIR)
        assert os.path.isdir(config.MODEL_DIR)

        for cat in config.CATEGORIES:
            cat_dir = os.path.join(config.SORTED_OUTPUT_DIR, cat)
            assert os.path.isdir(cat_dir)


class TestPreprocessing:
    """Test image preprocessing pipeline."""

    def test_preprocess_pil_image(self):
        from PIL import Image
        from src.preprocessing import preprocess_image_from_pil

        # Create a dummy RGB image
        img = Image.new("RGB", (640, 480), color=(128, 64, 32))
        result = preprocess_image_from_pil(img)

        assert isinstance(result, np.ndarray)
        assert result.shape == (1, 224, 224, 3)
        assert result.dtype == np.float32
        # MobileNetV2 preprocessing: pixels should be in [-1, 1]
        assert result.min() >= -1.0
        assert result.max() <= 1.0

    def test_preprocess_rgba_image(self):
        """RGBA images should be converted to RGB without error."""
        from PIL import Image
        from src.preprocessing import preprocess_image_from_pil

        img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
        result = preprocess_image_from_pil(img)
        assert result.shape == (1, 224, 224, 3)

    def test_preprocess_grayscale_image(self):
        """Grayscale images should be converted to RGB."""
        from PIL import Image
        from src.preprocessing import preprocess_image_from_pil

        img = Image.new("L", (200, 200), color=128)
        result = preprocess_image_from_pil(img)
        assert result.shape == (1, 224, 224, 3)

    def test_base64_round_trip(self):
        """Test encoding and decoding base64 images."""
        from PIL import Image
        from src.preprocessing import image_to_base64, preprocess_image_from_base64

        img = Image.new("RGB", (300, 300), color=(100, 150, 200))
        b64 = image_to_base64(img)

        assert b64.startswith("data:image/jpeg;base64,")

        preprocessed, original = preprocess_image_from_base64(b64)
        assert preprocessed.shape == (1, 224, 224, 3)
        assert isinstance(original, Image.Image)

    def test_create_thumbnail(self):
        from PIL import Image
        from src.preprocessing import create_thumbnail

        img = Image.new("RGB", (1000, 800), color=(0, 255, 0))
        thumb = create_thumbnail(img, size=(150, 150))

        assert max(thumb.size) <= 150


class TestDatasetManager:
    """Test dataset management functionality."""

    def test_init_creates_directories(self):
        from src.dataset_manager import DatasetManager

        dm = DatasetManager()
        for cat in config.CATEGORIES:
            cat_dir = os.path.join(config.SORTED_OUTPUT_DIR, cat)
            assert os.path.isdir(cat_dir)

    def test_save_and_get_stats(self):
        from PIL import Image
        from src.dataset_manager import DatasetManager

        dm = DatasetManager()

        # Create and save a test image
        test_img = Image.new("RGB", (224, 224), color=(255, 0, 0))
        result = dm.save_image(
            pil_image=test_img,
            category="Recyclable",
            confidence=0.95,
            all_scores={"Recyclable": 0.95, "Organic": 0.03,
                        "Hazardous": 0.01, "Non-Recyclable": 0.01},
        )

        assert result.get("success") is True
        assert "path" in result
        assert "filename" in result
        assert os.path.exists(result["path"])

        # Check stats
        stats = dm.get_statistics()
        assert stats["total"] >= 1
        assert stats["categories"]["Recyclable"]["count"] >= 1

        # Cleanup: delete the test image
        dm.delete_item("Recyclable", result["filename"])

    def test_save_invalid_category(self):
        from PIL import Image
        from src.dataset_manager import DatasetManager

        dm = DatasetManager()
        test_img = Image.new("RGB", (100, 100))
        result = dm.save_image(test_img, "InvalidCategory", 0.5)
        assert "error" in result

    def test_history_tracking(self):
        from PIL import Image
        from src.dataset_manager import DatasetManager

        dm = DatasetManager()
        test_img = Image.new("RGB", (100, 100), color=(0, 0, 255))

        result = dm.save_image(test_img, "Organic", 0.88)

        history = dm.get_history(limit=5)
        assert len(history) >= 1
        assert history[0]["category"] == "Organic"

        # Cleanup
        if result.get("success"):
            dm.delete_item("Organic", result["filename"])

    def test_gallery_pagination(self):
        from src.dataset_manager import DatasetManager

        dm = DatasetManager()
        gallery = dm.get_gallery("Hazardous", page=1, per_page=10)

        assert "items" in gallery
        assert "total" in gallery
        assert "page" in gallery
        assert "pages" in gallery

    def test_gallery_invalid_category(self):
        from src.dataset_manager import DatasetManager

        dm = DatasetManager()
        gallery = dm.get_gallery("FakeCategory")
        assert "error" in gallery


class TestInference:
    """Test inference engine (model-dependent tests are conditional)."""

    def test_singleton_pattern(self):
        from src.inference import WasteClassifier

        c1 = WasteClassifier()
        c2 = WasteClassifier()
        assert c1 is c2

    def test_get_status(self):
        from src.inference import WasteClassifier

        classifier = WasteClassifier()
        status = classifier.get_status()

        assert "loaded" in status
        assert "model_path" in status
        assert "categories" in status
        assert len(status["categories"]) == 4

    def test_predict_no_model(self):
        """If model is not loaded, predict should return an error."""
        from src.inference import WasteClassifier

        classifier = WasteClassifier()
        if not classifier.is_loaded:
            result = classifier.predict("fakebase64data")
            assert result["category"] is None
            assert "error" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
