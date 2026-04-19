"""
TrashSortAI — Model Training Script
======================================
Trains a MobileNetV2-based waste classification model using transfer learning.

Usage:
    python train.py

The script expects the Kaggle Waste Classification Dataset to be extracted
into data/training_data/ with the following structure:
    data/training_data/
    ├── Hazardous/
    │   ├── Batteries/
    │   ├── Chemical-Waste/
    │   └── Medical-Waste/
    ├── Non-Recyclable/
    │   ├── Plastic-Wrappers/
    │   ├── Styrofoam/
    │   └── Food-Cups/
    ├── Organic/
    │   ├── Food-Waste/
    │   └── Green-Waste/
    └── Recyclable/
        ├── Paper/
        ├── Glass/
        └── Plastic-Bottles/

Training uses a two-phase approach:
  Phase 1: Freeze MobileNetV2 base, train classification head only
  Phase 2: Unfreeze top layers, fine-tune entire model with low learning rate
"""

import os
import sys
import json
import logging
import numpy as np
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Project imports
import config


def check_dataset():
    """Verify that the training dataset exists and has the expected structure."""
    if not os.path.exists(config.TRAINING_DATA_DIR):
        logger.error(
            f"Training data directory not found: {config.TRAINING_DATA_DIR}\n"
            "Please download the Kaggle Waste Classification Dataset and extract it there.\n"
            "Dataset: https://www.kaggle.com/datasets/phenomsg/waste-classification"
        )
        return False

    found_categories = []
    total_images = 0

    for category in config.CATEGORIES:
        cat_dir = os.path.join(config.TRAINING_DATA_DIR, category)
        if not os.path.exists(cat_dir):
            logger.warning(f"Category directory missing: {cat_dir}")
            continue

        found_categories.append(category)

        # Count images recursively (subcategories may have nested folders)
        cat_count = 0
        for root, dirs, files in os.walk(cat_dir):
            cat_count += len(
                [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            )

        total_images += cat_count
        logger.info(f"  {category}: {cat_count:,} images")

    if not found_categories:
        logger.error("No category directories found in training data!")
        return False

    logger.info(f"Total training images found: {total_images:,}")
    logger.info(f"Categories: {found_categories}")

    if total_images < 100:
        logger.warning(
            "Very few training images found. Model performance may be poor."
        )

    return True


def build_model(num_classes):
    """
    Build a MobileNetV2-based classification model.
    
    Architecture:
        MobileNetV2 (pre-trained, frozen) →
        GlobalAveragePooling2D →
        Dense(256, relu) →
        Dropout(0.5) →
        Dense(num_classes, softmax)
    
    Args:
        num_classes: Number of output classes
        
    Returns:
        Compiled Keras model
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    logger.info("Building MobileNetV2-based model...")

    # Load pre-trained MobileNetV2 (without top classification layer)
    base_model = keras.applications.MobileNetV2(
        input_shape=config.INPUT_SHAPE,
        include_top=False,
        weights="imagenet",
    )

    # Freeze the base model for Phase 1
    base_model.trainable = False

    # Build classification head
    model = keras.Sequential([
        # Input preprocessing
        layers.InputLayer(input_shape=config.INPUT_SHAPE),
        
        # Pre-trained feature extractor
        base_model,
        
        # Classification head
        layers.GlobalAveragePooling2D(),
        layers.Dense(config.DENSE_UNITS, activation="relu"),
        layers.Dropout(config.DROPOUT_RATE),
        layers.Dense(num_classes, activation="softmax"),
    ])

    # Compile for Phase 1
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE_PHASE1),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary(print_fn=logger.info)
    return model, base_model


def create_data_generators():
    """
    Create training and validation data generators with augmentation.
    
    Returns:
        tuple: (train_generator, val_generator, class_indices)
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    # Training generator with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 127.5,         # Scale to [0, 2]
        preprocessing_function=lambda x: x - 1.0,  # Shift to [-1, 1]
        rotation_range=config.AUGMENTATION_CONFIG["rotation_range"],
        width_shift_range=config.AUGMENTATION_CONFIG["width_shift_range"],
        height_shift_range=config.AUGMENTATION_CONFIG["height_shift_range"],
        shear_range=config.AUGMENTATION_CONFIG["shear_range"],
        zoom_range=config.AUGMENTATION_CONFIG["zoom_range"],
        horizontal_flip=config.AUGMENTATION_CONFIG["horizontal_flip"],
        brightness_range=config.AUGMENTATION_CONFIG["brightness_range"],
        fill_mode=config.AUGMENTATION_CONFIG["fill_mode"],
        validation_split=config.VALIDATION_SPLIT,
    )

    # Validation generator (no augmentation, just rescaling)
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 127.5,
        preprocessing_function=lambda x: x - 1.0,
        validation_split=config.VALIDATION_SPLIT,
    )

    logger.info(f"Loading training data from {config.TRAINING_DATA_DIR}...")

    train_generator = train_datagen.flow_from_directory(
        config.TRAINING_DATA_DIR,
        target_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=42,
    )

    val_generator = val_datagen.flow_from_directory(
        config.TRAINING_DATA_DIR,
        target_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=42,
    )

    # Log class mapping
    class_indices = train_generator.class_indices
    logger.info(f"Class mapping: {class_indices}")
    logger.info(f"Training samples: {train_generator.samples:,}")
    logger.info(f"Validation samples: {val_generator.samples:,}")

    return train_generator, val_generator, class_indices


def train():
    """Execute the full two-phase training pipeline."""
    import tensorflow as tf
    from tensorflow import keras

    logger.info("=" * 60)
    logger.info("TrashSortAI — Model Training")
    logger.info("=" * 60)

    # Check dataset
    if not check_dataset():
        sys.exit(1)

    # Create data generators
    train_gen, val_gen, class_indices = create_data_generators()
    num_classes = len(class_indices)

    # Build model
    model, base_model = build_model(num_classes)

    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=config.MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # ─── Phase 1: Train Classification Head ─────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 1: Training classification head (base frozen)")
    logger.info("=" * 60)

    history_phase1 = model.fit(
        train_gen,
        epochs=config.EPOCHS_PHASE1,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    phase1_val_acc = max(history_phase1.history["val_accuracy"])
    logger.info(f"Phase 1 best validation accuracy: {phase1_val_acc:.4f}")

    # ─── Phase 2: Fine-tune Top Layers ──────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2: Fine-tuning top layers of base model")
    logger.info("=" * 60)

    # Unfreeze the base model from a certain layer
    base_model.trainable = True
    for layer in base_model.layers[:config.FINE_TUNE_AT]:
        layer.trainable = False

    trainable_count = sum(
        1 for layer in base_model.layers if layer.trainable
    )
    logger.info(
        f"Unfroze {trainable_count} layers "
        f"(from layer {config.FINE_TUNE_AT} onwards)"
    )

    # Recompile with lower learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE_PHASE2),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history_phase2 = model.fit(
        train_gen,
        epochs=config.EPOCHS_PHASE2,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    phase2_val_acc = max(history_phase2.history["val_accuracy"])
    logger.info(f"Phase 2 best validation accuracy: {phase2_val_acc:.4f}")

    # ─── Save Final Model ───────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("Saving final model...")
    logger.info("=" * 60)

    model.save(config.MODEL_PATH)
    logger.info(f"Model saved to: {config.MODEL_PATH}")

    # Save class indices mapping
    indices_path = os.path.join(config.MODEL_DIR, "class_indices.json")
    with open(indices_path, "w") as f:
        json.dump(class_indices, f, indent=2)
    logger.info(f"Class indices saved to: {indices_path}")

    # Save training history
    history_data = {
        "phase1": {
            k: [float(v) for v in vals]
            for k, vals in history_phase1.history.items()
        },
        "phase2": {
            k: [float(v) for v in vals]
            for k, vals in history_phase2.history.items()
        },
        "best_val_accuracy_phase1": float(phase1_val_acc),
        "best_val_accuracy_phase2": float(phase2_val_acc),
        "class_indices": class_indices,
        "trained_at": datetime.now().isoformat(),
    }

    history_path = os.path.join(config.MODEL_DIR, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history_data, f, indent=2)
    logger.info(f"Training history saved to: {history_path}")

    # ─── Evaluation ─────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("Final Evaluation")
    logger.info("=" * 60)

    val_loss, val_acc = model.evaluate(val_gen, verbose=1)
    logger.info(f"Validation Loss: {val_loss:.4f}")
    logger.info(f"Validation Accuracy: {val_acc:.4f}")

    # Generate predictions for confusion matrix
    try:
        from sklearn.metrics import classification_report, confusion_matrix

        val_gen.reset()
        predictions = model.predict(val_gen, verbose=1)
        y_pred = np.argmax(predictions, axis=1)
        y_true = val_gen.classes

        # Only use as many predictions as we have true labels
        y_pred = y_pred[: len(y_true)]

        # Classification report
        target_names = list(class_indices.keys())
        report = classification_report(y_true, y_pred, target_names=target_names)
        logger.info(f"\nClassification Report:\n{report}")

        # Save confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        cm_data = {
            "matrix": cm.tolist(),
            "labels": target_names,
        }
        cm_path = os.path.join(config.MODEL_DIR, "confusion_matrix.json")
        with open(cm_path, "w") as f:
            json.dump(cm_data, f, indent=2)
        logger.info(f"Confusion matrix saved to: {cm_path}")

    except ImportError:
        logger.warning("scikit-learn not available, skipping classification report")

    logger.info("\n" + "=" * 60)
    logger.info("Training complete!")
    logger.info(f"Model saved to: {config.MODEL_PATH}")
    logger.info("You can now run 'python app.py' to start the web application.")
    logger.info("=" * 60)


if __name__ == "__main__":
    train()
