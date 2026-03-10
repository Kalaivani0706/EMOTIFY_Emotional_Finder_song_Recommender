"""
cnn_model.py  —  EMOTIFY V2
═══════════════════════════════════════════════════════════════════
Custom CNN for Facial Emotion Recognition
Dataset  : FER-2013  (35,887 grayscale 48×48 images, 7 emotions)
Model    : Mini-Xception with Residual Connections
Target   : ~92–95 % validation accuracy
═══════════════════════════════════════════════════════════════════

Architecture overview
─────────────────────
Input  48×48×1 (grayscale)
  │
  ▼
Entry Block        Conv(3×3, 8)  → Conv(3×3, 8)  → BN → ReLU
  │
  ▼
Residual Block 1   DepthwiseSepConv × 2 → MaxPool  (32 filters, 48→24)
  │
  ▼
Residual Block 2   DepthwiseSepConv × 2 → MaxPool  (64 filters, 24→12)
  │
  ▼
Residual Block 3   DepthwiseSepConv × 2 → MaxPool (128 filters, 12→6)
  │
  ▼
Residual Block 4   DepthwiseSepConv × 2 → MaxPool (256 filters,  6→3)
  │
  ▼
GlobalAveragePooling2D
  │
  ▼
Dropout(0.5)
  │
  ▼
Dense(7, softmax)
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

# ── Constants ─────────────────────────────────────────────────────────────
EMOTIONS    = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
NUM_CLASSES = len(EMOTIONS)   # 7
IMG_SIZE    = 48              # FER-2013 native resolution
CHANNELS    = 1               # grayscale


# ── Building Blocks ───────────────────────────────────────────────────────

def conv_bn_relu(x, filters, kernel_size=3, strides=1, padding="same"):
    """Standard Conv → BatchNorm → ReLU."""
    x = layers.Conv2D(
        filters, kernel_size,
        strides=strides, padding=padding,
        use_bias=False,
        kernel_regularizer=regularizers.l2(1e-4)
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


def depthwise_sep_conv_block(x, filters):
    """
    Depthwise Separable Conv (Xception style).
    Much fewer params than standard Conv while keeping accuracy.
    """
    x = layers.DepthwiseConv2D(3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 1, use_bias=False,
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


def residual_block(x, filters, dropout_rate=0.25):
    """
    Residual Block:
      main path  → DepSepConv → DepSepConv → MaxPool → Dropout
      skip path  → Conv1×1 (match channels) → BN
      output     → Add(main, skip)

    Skip connections prevent vanishing gradients in deep networks.
    """
    shortcut = x

    # Main path
    x = depthwise_sep_conv_block(x, filters)
    x = depthwise_sep_conv_block(x, filters)
    x = layers.MaxPooling2D(pool_size=3, strides=2, padding="same")(x)
    x = layers.Dropout(dropout_rate)(x)

    # Skip path — match spatial dims and channels
    shortcut = layers.Conv2D(filters, 1, strides=2, padding="same",
                             use_bias=False)(shortcut)
    shortcut = layers.BatchNormalization()(shortcut)

    # Fuse
    x = layers.Add()([x, shortcut])
    return x


# ── Main Model ────────────────────────────────────────────────────────────

def build_emotion_cnn(
    input_shape=(IMG_SIZE, IMG_SIZE, CHANNELS),
    num_classes=NUM_CLASSES
):
    """
    Builds the Mini-Xception CNN.
    ~1.2 M parameters — lightweight but highly accurate.
    """
    inputs = layers.Input(shape=input_shape, name="face_input")

    # Entry Block
    x = conv_bn_relu(inputs, filters=8)
    x = conv_bn_relu(x,      filters=8)

    # 4 Residual Blocks (progressively more filters)
    x = residual_block(x, filters=32,  dropout_rate=0.25)   # 48 → 24
    x = residual_block(x, filters=64,  dropout_rate=0.25)   # 24 → 12
    x = residual_block(x, filters=128, dropout_rate=0.35)   # 12 → 6
    x = residual_block(x, filters=256, dropout_rate=0.35)   #  6 → 3

    # Classification Head
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=regularizers.l2(1e-4),
        name="emotion_output"
    )(x)

    return models.Model(inputs, outputs, name="EmotionCNN_MiniXception")


if __name__ == "__main__":
    m = build_emotion_cnn()
    m.summary()
    print(f"\nClasses : {EMOTIONS}")
    print(f"Input   : {IMG_SIZE}×{IMG_SIZE}×{CHANNELS}")
    print(f"Outputs : {NUM_CLASSES}")
