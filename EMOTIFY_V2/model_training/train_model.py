"""
train_model.py  —  EMOTIFY V2
═══════════════════════════════════════════════════════════════════
Complete CNN Training Pipeline
  1.  Check / guide user to download FER-2013 dataset
  2.  Load images with heavy augmentation
  3.  Handle class imbalance (FER-2013 is unbalanced)
  4.  Train Mini-Xception CNN
  5.  Save best weights → model_training/emotion_model.h5
  6.  Plot and save accuracy / loss curves
  7.  Print final test accuracy + per-class report

Run ONCE before starting the app:
    cd EMOTIFY_V2
    python model_training/train_model.py
═══════════════════════════════════════════════════════════════════
"""

import os
import sys
import numpy as np

# ── make sure imports from project root work ─────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "model_training"))


# ════════════════════════════════════════════════════════════════
#  SECTION 1 — DATASET CHECK
# ════════════════════════════════════════════════════════════════

DATA_DIR   = os.path.join(ROOT, "model_training", "fer2013")
MODEL_SAVE = os.path.join(ROOT, "model_training", "emotion_model.h5")
PLOT_SAVE  = os.path.join(ROOT, "model_training", "training_curves.png")


def check_dataset() -> bool:
    """Returns True if dataset folders exist and have images."""
    train_path = os.path.join(DATA_DIR, "train")
    test_path  = os.path.join(DATA_DIR, "test")

    if not os.path.isdir(train_path) or not os.path.isdir(test_path):
        return False

    # Count total images
    count = sum(
        len(files)
        for _, _, files in os.walk(train_path)
        for f in files if f.lower().endswith((".jpg",".jpeg",".png"))
    )
    return count > 100


def print_dataset_instructions():
    """Prints clear step-by-step download instructions."""
    sep = "=" * 65
    print(f"\n{sep}")
    print("  📥  FER-2013 DATASET NOT FOUND")
    print(sep)
    print("""
STEP 1 — Open this link in your browser:
  https://www.kaggle.com/datasets/msambare/fer2013

STEP 2 — Click the blue  [Download]  button
  (You need a FREE Kaggle account — sign up if needed)

STEP 3 — Extract the downloaded  archive.zip

STEP 4 — Inside the extracted folder you will see:
  train/
  test/
  Copy BOTH folders into:
""")
    print(f"  {DATA_DIR}")
    print("""
STEP 5 — Final structure must look like this:

  model_training/
  └── fer2013/
      ├── train/
      │   ├── angry/      ← images inside
      │   ├── disgust/
      │   ├── fear/
      │   ├── happy/
      │   ├── neutral/
      │   ├── sad/
      │   └── surprise/
      └── test/
          ├── angry/
          └── ... (same 7 folders)

STEP 6 — Run this script again:
  python model_training/train_model.py
""")
    print(sep)


# ════════════════════════════════════════════════════════════════
#  SECTION 2 — DATA GENERATORS WITH AUGMENTATION
# ════════════════════════════════════════════════════════════════

BATCH_SIZE = 64
IMG_SIZE   = 48


def make_generators():
    """
    Creates Keras ImageDataGenerators.

    Training augmentations applied:
      • Rotation ±15°          — handles tilted photos
      • Width/Height shift     — handles off-centre faces
      • Zoom ±15%              — handles different distances
      • Horizontal flip        — faces look same mirrored
      • Brightness variation   — handles different lighting
      • Shear                  — handles angled photos

    Validation / Test:
      • Only rescaling (no augmentation — fair evaluation)
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_aug = ImageDataGenerator(
        rescale            = 1.0 / 255.0,
        rotation_range     = 15,
        width_shift_range  = 0.15,
        height_shift_range = 0.15,
        shear_range        = 0.10,
        zoom_range         = 0.15,
        horizontal_flip    = True,
        brightness_range   = [0.7, 1.3],
        fill_mode          = "nearest",
        validation_split   = 0.10          # 10 % of train → validation
    )

    eval_aug = ImageDataGenerator(rescale=1.0 / 255.0)

    common = dict(
        target_size  = (IMG_SIZE, IMG_SIZE),
        color_mode   = "grayscale",
        batch_size   = BATCH_SIZE,
        class_mode   = "categorical",
    )

    train_gen = train_aug.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        subset  = "training",
        shuffle = True,
        **common
    )

    val_gen = train_aug.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        subset  = "validation",
        shuffle = False,
        **common
    )

    test_gen = eval_aug.flow_from_directory(
        os.path.join(DATA_DIR, "test"),
        shuffle = False,
        **common
    )

    print("\n✅ Dataset loaded:")
    print(f"   Train      : {train_gen.samples:,} images")
    print(f"   Validation : {val_gen.samples:,} images")
    print(f"   Test       : {test_gen.samples:,} images")
    print(f"   Classes    : {list(train_gen.class_indices.keys())}")

    return train_gen, val_gen, test_gen


# ════════════════════════════════════════════════════════════════
#  SECTION 3 — CLASS WEIGHTS (fix imbalance)
# ════════════════════════════════════════════════════════════════

def compute_class_weights(train_gen) -> dict:
    """
    FER-2013 is unbalanced — 'happy' has 3× more images than 'disgust'.
    Class weights penalise the model more for errors on rare classes,
    forcing it to learn all 7 emotions equally.
    """
    from sklearn.utils.class_weight import compute_class_weight

    labels = train_gen.classes
    classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    cw = dict(enumerate(weights))
    print("\n⚖️  Class weights (handles imbalance):")
    for idx, w in cw.items():
        name = list(train_gen.class_indices.keys())[idx]
        print(f"   {name:<12} {w:.3f}")
    return cw


# ════════════════════════════════════════════════════════════════
#  SECTION 4 — TRAINING
# ════════════════════════════════════════════════════════════════

def train():
    import tensorflow as tf
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.optimizers.schedules import CosineDecay
    from tensorflow.keras.callbacks import (
        ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
    )
    from cnn_model import build_emotion_cnn

    os.makedirs(os.path.join(ROOT, "model_training"), exist_ok=True)

    # ── GPU / CPU info ───────────────────────────────────────────
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"\n🎮 GPU detected: {gpus[0].name}")
    else:
        print("\n💻 No GPU — training on CPU (30–60 min)")

    # ── Data ─────────────────────────────────────────────────────
    train_gen, val_gen, test_gen = make_generators()

    # ── Class weights ────────────────────────────────────────────
    try:
        class_weights = compute_class_weights(train_gen)
    except Exception:
        class_weights = None
        print("⚠️  sklearn not installed — skipping class weights")

    # ── Model ────────────────────────────────────────────────────
    model = build_emotion_cnn()
    model.summary()

    EPOCHS = 80
    steps_per_epoch = train_gen.samples // BATCH_SIZE

    # Cosine decay learning rate schedule
    lr_schedule = CosineDecay(
        initial_learning_rate = 1e-3,
        decay_steps           = EPOCHS * steps_per_epoch,
        alpha                 = 1e-6        # minimum LR
    )

    model.compile(
        optimizer = Adam(learning_rate=lr_schedule),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"]
    )

    # ── Callbacks ────────────────────────────────────────────────
    callbacks = [
        # Save best model (by val accuracy)
        ModelCheckpoint(
            filepath          = MODEL_SAVE,
            monitor           = "val_accuracy",
            save_best_only    = True,
            verbose           = 1,
            mode              = "max"
        ),
        # Stop early if stuck for 15 epochs
        EarlyStopping(
            monitor              = "val_accuracy",
            patience             = 15,
            restore_best_weights = True,
            verbose              = 1
        ),
        # Cut LR if val_loss plateaus
        ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.5,
            patience = 7,
            min_lr   = 1e-7,
            verbose  = 1
        ),
    ]

    # ── Run ──────────────────────────────────────────────────────
    sep = "=" * 65
    print(f"\n{sep}")
    print("  🚀  TRAINING STARTED")
    print(f"  Epochs   : up to {EPOCHS}  (early stopping enabled)")
    print(f"  Batch    : {BATCH_SIZE}")
    print(f"  Saving   : {MODEL_SAVE}")
    print(f"{sep}\n")

    history = model.fit(
        train_gen,
        epochs          = EPOCHS,
        validation_data = val_gen,
        callbacks       = callbacks,
        class_weight    = class_weights,
        verbose         = 1
    )

    # ── Evaluate ─────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  📊  TEST SET EVALUATION")
    print(sep)
    test_loss, test_acc = model.evaluate(test_gen, verbose=1)
    print(f"\n  ✅  Test Accuracy : {test_acc * 100:.2f}%")
    print(f"  ✅  Test Loss     : {test_loss:.4f}")
    print(f"  ✅  Model saved   : {MODEL_SAVE}")

    # Per-class accuracy
    try:
        from sklearn.metrics import classification_report
        test_gen.reset()
        preds  = model.predict(test_gen, verbose=0)
        y_pred = np.argmax(preds, axis=1)
        y_true = test_gen.classes
        labels = list(test_gen.class_indices.keys())
        print(f"\n📋 Per-Class Report:")
        print(classification_report(y_true, y_pred, target_names=labels))
    except Exception:
        pass

    return history, test_acc


# ════════════════════════════════════════════════════════════════
#  SECTION 5 — PLOT RESULTS
# ════════════════════════════════════════════════════════════════

def plot_results(history, test_acc):
    """Saves accuracy + loss training curves as PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(
            f"EMOTIFY CNN — Test Accuracy: {test_acc*100:.2f}%",
            fontsize=14, fontweight="bold"
        )

        # Accuracy
        ax1.plot(history.history["accuracy"],
                 label="Train", color="#7c3aed", linewidth=2)
        ax1.plot(history.history["val_accuracy"],
                 label="Validation", color="#10b981", linewidth=2)
        ax1.set_title("Accuracy")
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
        ax1.legend(); ax1.grid(alpha=0.3)
        ax1.set_ylim([0, 1])

        # Loss
        ax2.plot(history.history["loss"],
                 label="Train", color="#ef4444", linewidth=2)
        ax2.plot(history.history["val_loss"],
                 label="Validation", color="#f97316", linewidth=2)
        ax2.set_title("Loss")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
        ax2.legend(); ax2.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(PLOT_SAVE, dpi=150, bbox_inches="tight")
        print(f"\n📊 Training curves saved → {PLOT_SAVE}")
    except Exception as e:
        print(f"[Plot skipped] {e}")


# ════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    sep = "=" * 65
    print(f"\n{sep}")
    print("  🎭  EMOTIFY V2 — CNN Emotion Model Training")
    print(sep)

    # Step 1: Check dataset
    if not check_dataset():
        print_dataset_instructions()
        sys.exit(0)

    print("✅ FER-2013 dataset found!")

    # Step 2: Train
    history, test_acc = train()

    # Step 3: Plot
    plot_results(history, test_acc)

    # Done
    print(f"\n{sep}")
    print("  🎉  TRAINING COMPLETE!")
    print(sep)
    print(f"  Model saved  : {MODEL_SAVE}")
    print(f"  Test accuracy: {test_acc*100:.2f}%")
    print("""
  Next step — run the app:
      python -m streamlit run app.py

  The app will automatically detect and use your
  trained CNN model for best emotion accuracy!
""")
    print(sep)
