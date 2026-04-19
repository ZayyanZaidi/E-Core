"""
TrashSortAI — Dataset Manager
================================
Manages the sorted output dataset, completely separate from training data.
Handles saving classified images, tracking metadata, and providing statistics.
"""

import os
import json
import time
import uuid
import logging
from datetime import datetime
from collections import defaultdict
from PIL import Image

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.preprocessing import create_thumbnail, image_to_base64

logger = logging.getLogger(__name__)


class DatasetManager:
    """
    Manages the sorted output dataset.
    
    Sorted images are saved to data/sorted_output/{category}/ with
    JSON sidecar files containing metadata. This dataset is completely
    separate from the training data in data/training_data/.
    """

    def __init__(self):
        self.output_dir = config.SORTED_OUTPUT_DIR
        self.history = []  # In-memory classification history
        self._ensure_directories()

    def _ensure_directories(self):
        """Create category directories in sorted output if they don't exist."""
        for category in config.CATEGORIES:
            cat_dir = os.path.join(self.output_dir, category)
            os.makedirs(cat_dir, exist_ok=True)

    def save_image(self, pil_image, category, confidence, all_scores=None,
                   user_corrected=False, original_category=None):
        """
        Save a classified image to the sorted output dataset.
        
        Args:
            pil_image: PIL.Image object to save
            category: Predicted/corrected category name
            confidence: Classification confidence score
            all_scores: Dict of scores for all categories
            user_corrected: Whether the user corrected the classification
            original_category: Original predicted category (if corrected)
            
        Returns:
            dict with save result including file path and metadata
        """
        if category not in config.CATEGORIES:
            return {"error": f"Invalid category: {category}"}

        try:
            # Generate unique filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            unique_id = str(uuid.uuid4())[:8]
            filename = f"{category}_{timestamp}_{unique_id}"

            # Save paths
            cat_dir = os.path.join(self.output_dir, category)
            image_path = os.path.join(cat_dir, f"{filename}.jpg")
            meta_path = os.path.join(cat_dir, f"{filename}.json")
            thumb_path = os.path.join(cat_dir, f"{filename}_thumb.jpg")

            # Convert to RGB and save image
            if pil_image.mode != "RGB":
                pil_image = pil_image.convert("RGB")
            pil_image.save(image_path, "JPEG", quality=90)

            # Save thumbnail
            thumbnail = create_thumbnail(pil_image)
            thumbnail.save(thumb_path, "JPEG", quality=80)

            # Create metadata sidecar
            metadata = {
                "id": unique_id,
                "filename": f"{filename}.jpg",
                "category": category,
                "confidence": confidence,
                "all_scores": all_scores or {},
                "timestamp": datetime.now().isoformat(),
                "unix_timestamp": time.time(),
                "user_corrected": user_corrected,
                "original_category": original_category,
                "image_size": list(pil_image.size),
            }

            with open(meta_path, "w") as f:
                json.dump(metadata, f, indent=2)

            # Add to in-memory history
            history_entry = {
                **metadata,
                "thumbnail_base64": image_to_base64(thumbnail),
            }
            self.history.insert(0, history_entry)

            # Trim history if needed
            if len(self.history) > config.MAX_HISTORY_ITEMS:
                self.history = self.history[: config.MAX_HISTORY_ITEMS]

            logger.info(
                f"Saved {filename}.jpg to {category}/ "
                f"(confidence: {confidence:.2%}, corrected: {user_corrected})"
            )

            return {
                "success": True,
                "path": image_path,
                "filename": f"{filename}.jpg",
                "category": category,
                "metadata": metadata,
            }

        except Exception as e:
            logger.error(f"Failed to save image: {e}")
            return {"error": str(e)}

    def get_statistics(self):
        """
        Get statistics about the sorted output dataset.
        
        Returns:
            dict with counts per category, total, and recent activity
        """
        stats = {
            "total": 0,
            "categories": {},
            "recent_count_24h": 0,
        }

        cutoff_24h = time.time() - (24 * 3600)

        for category in config.CATEGORIES:
            cat_dir = os.path.join(self.output_dir, category)
            if not os.path.exists(cat_dir):
                stats["categories"][category] = {
                    "count": 0,
                    "color": config.CATEGORY_META[category]["color"],
                    "icon": config.CATEGORY_META[category]["icon"],
                }
                continue

            # Count image files (not metadata or thumbnails)
            image_files = [
                f for f in os.listdir(cat_dir)
                if f.endswith((".jpg", ".jpeg", ".png"))
                and not f.endswith("_thumb.jpg")
            ]
            count = len(image_files)

            # Count recent (24h) items from metadata
            recent = 0
            for f in os.listdir(cat_dir):
                if f.endswith(".json"):
                    try:
                        meta_path = os.path.join(cat_dir, f)
                        with open(meta_path) as mf:
                            meta = json.load(mf)
                        if meta.get("unix_timestamp", 0) > cutoff_24h:
                            recent += 1
                    except (json.JSONDecodeError, KeyError):
                        pass

            stats["categories"][category] = {
                "count": count,
                "color": config.CATEGORY_META[category]["color"],
                "icon": config.CATEGORY_META[category]["icon"],
                "recent_24h": recent,
            }
            stats["total"] += count
            stats["recent_count_24h"] += recent

        return stats

    def get_gallery(self, category, page=1, per_page=20):
        """
        Get paginated gallery of images from a category.
        
        Args:
            category: Category name
            page: Page number (1-indexed)
            per_page: Items per page
            
        Returns:
            dict with gallery items and pagination info
        """
        if category not in config.CATEGORIES:
            return {"error": f"Invalid category: {category}"}

        cat_dir = os.path.join(self.output_dir, category)
        if not os.path.exists(cat_dir):
            return {"items": [], "total": 0, "page": page, "pages": 0}

        # Get all metadata files, sorted by timestamp (newest first)
        meta_files = sorted(
            [f for f in os.listdir(cat_dir) if f.endswith(".json")],
            reverse=True,
        )

        total = len(meta_files)
        pages = max(1, (total + per_page - 1) // per_page)
        page = min(page, pages)

        # Paginate
        start = (page - 1) * per_page
        end = start + per_page
        page_files = meta_files[start:end]

        items = []
        for meta_file in page_files:
            try:
                meta_path = os.path.join(cat_dir, meta_file)
                with open(meta_path) as f:
                    meta = json.load(f)

                # Load thumbnail
                thumb_name = meta_file.replace(".json", "_thumb.jpg")
                thumb_path = os.path.join(cat_dir, thumb_name)
                if os.path.exists(thumb_path):
                    thumb_img = Image.open(thumb_path)
                    meta["thumbnail_base64"] = image_to_base64(thumb_img)
                else:
                    meta["thumbnail_base64"] = None

                items.append(meta)
            except (json.JSONDecodeError, KeyError, IOError) as e:
                logger.warning(f"Failed to load metadata {meta_file}: {e}")

        return {
            "items": items,
            "total": total,
            "page": page,
            "pages": pages,
            "category": category,
        }

    def get_history(self, limit=20):
        """
        Get recent classification history.
        
        Args:
            limit: Maximum number of items to return
            
        Returns:
            list of recent classification entries
        """
        return self.history[:limit]

    def delete_item(self, category, filename):
        """
        Delete a sorted item from the dataset.
        
        Args:
            category: Category name
            filename: Image filename
            
        Returns:
            dict with deletion result
        """
        if category not in config.CATEGORIES:
            return {"error": f"Invalid category: {category}"}

        cat_dir = os.path.join(self.output_dir, category)
        base_name = os.path.splitext(filename)[0]

        deleted = []
        for ext in [".jpg", ".json", "_thumb.jpg"]:
            file_path = os.path.join(cat_dir, base_name + ext)
            if os.path.exists(file_path):
                os.remove(file_path)
                deleted.append(base_name + ext)

        # Remove from history
        self.history = [
            h for h in self.history
            if h.get("filename") != filename
        ]

        return {
            "success": True,
            "deleted": deleted,
            "category": category,
        }
