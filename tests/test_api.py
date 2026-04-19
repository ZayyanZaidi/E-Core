"""
TrashSortAI — API Endpoint Tests
====================================
Tests for Flask REST API endpoints.
"""

import os
import sys
import json
import base64
import pytest
from io import BytesIO
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def client():
    """Create a test client for the Flask app."""
    from app import app
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


@pytest.fixture
def sample_image_base64():
    """Generate a sample base64-encoded test image."""
    img = Image.new("RGB", (224, 224), color=(100, 150, 200))
    buffer = BytesIO()
    img.save(buffer, format="JPEG")
    buffer.seek(0)
    b64 = base64.b64encode(buffer.read()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


class TestPageRoutes:
    """Test page serving endpoints."""

    def test_index_page(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert b"TrashSortAI" in response.data

    def test_404_handler(self, client):
        response = client.get("/nonexistent-page")
        assert response.status_code == 404
        data = json.loads(response.data)
        assert "error" in data


class TestClassifyEndpoint:
    """Test /api/classify endpoint."""

    def test_classify_no_body(self, client):
        response = client.post("/api/classify", content_type="application/json")
        assert response.status_code == 400

    def test_classify_no_image_key(self, client):
        response = client.post(
            "/api/classify",
            data=json.dumps({"data": "something"}),
            content_type="application/json",
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "error" in data

    def test_classify_with_image(self, client, sample_image_base64):
        """Test classification endpoint (returns prediction or model-not-loaded error)."""
        response = client.post(
            "/api/classify",
            data=json.dumps({"image": sample_image_base64}),
            content_type="application/json",
        )
        # Should return 200 (with prediction) or 503 (model not loaded)
        assert response.status_code in [200, 503]
        data = json.loads(response.data)
        # Either has a category or an error
        assert "category" in data or "error" in data


class TestSaveEndpoint:
    """Test /api/save endpoint."""

    def test_save_no_body(self, client):
        response = client.post("/api/save", content_type="application/json")
        assert response.status_code == 400

    def test_save_missing_fields(self, client):
        response = client.post(
            "/api/save",
            data=json.dumps({"image": "test"}),
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_save_valid(self, client, sample_image_base64):
        """Test saving an image to the sorted dataset."""
        response = client.post(
            "/api/save",
            data=json.dumps({
                "image": sample_image_base64,
                "category": "Recyclable",
                "confidence": 0.95,
            }),
            content_type="application/json",
        )
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data.get("success") is True

        # Cleanup
        if "filename" in data:
            client.post(
                "/api/delete",
                data=json.dumps({
                    "category": "Recyclable",
                    "filename": data["filename"],
                }),
                content_type="application/json",
            )

    def test_save_invalid_category(self, client, sample_image_base64):
        response = client.post(
            "/api/save",
            data=json.dumps({
                "image": sample_image_base64,
                "category": "InvalidCat",
                "confidence": 0.5,
            }),
            content_type="application/json",
        )
        assert response.status_code == 400


class TestStatsEndpoint:
    """Test /api/stats endpoint."""

    def test_get_stats(self, client):
        response = client.get("/api/stats")
        assert response.status_code == 200
        data = json.loads(response.data)
        assert "total" in data
        assert "categories" in data
        assert len(data["categories"]) == 4


class TestHistoryEndpoint:
    """Test /api/history endpoint."""

    def test_get_history(self, client):
        response = client.get("/api/history")
        assert response.status_code == 200
        data = json.loads(response.data)
        assert isinstance(data, list)

    def test_get_history_with_limit(self, client):
        response = client.get("/api/history?limit=5")
        assert response.status_code == 200
        data = json.loads(response.data)
        assert len(data) <= 5


class TestGalleryEndpoint:
    """Test /api/gallery/<category> endpoint."""

    def test_get_gallery(self, client):
        response = client.get("/api/gallery/Recyclable")
        assert response.status_code == 200
        data = json.loads(response.data)
        assert "items" in data
        assert "total" in data
        assert "page" in data

    def test_get_gallery_invalid_category(self, client):
        response = client.get("/api/gallery/FakeCategory")
        assert response.status_code == 400


class TestModelStatusEndpoint:
    """Test /api/model/status endpoint."""

    def test_get_model_status(self, client):
        response = client.get("/api/model/status")
        assert response.status_code == 200
        data = json.loads(response.data)
        assert "loaded" in data
        assert "categories" in data


class TestCategoriesEndpoint:
    """Test /api/categories endpoint."""

    def test_get_categories(self, client):
        response = client.get("/api/categories")
        assert response.status_code == 200
        data = json.loads(response.data)
        assert isinstance(data, list)
        assert len(data) == 4

        for cat in data:
            assert "name" in cat
            assert "color" in cat
            assert "icon" in cat
            assert "description" in cat
            assert "subcategories" in cat


class TestDeleteEndpoint:
    """Test /api/delete endpoint."""

    def test_delete_no_body(self, client):
        response = client.post("/api/delete", content_type="application/json")
        assert response.status_code == 400

    def test_delete_missing_fields(self, client):
        response = client.post(
            "/api/delete",
            data=json.dumps({"category": "Recyclable"}),
            content_type="application/json",
        )
        assert response.status_code == 400


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
