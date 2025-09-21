import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =========================
# Paths and Config
# =========================
DATA_DIR = "data"   # should contain "train" and "val" folders
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.keras")
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 30   # longer because we use transfer learning

# =========================
# Data Generators
# =========================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_gen = val_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "val"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

num_classes = len(train_gen.class_indices)

# =========================
# Model: Transfer Learning with MobileNetV2
# =========================
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False  # freeze base model initially

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(num_classes, activation="softmax")
])

# =========================
# Compile
# =========================
model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# =========================
# Callbacks
# =========================
callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True),
    ModelCheckpoint(MODEL_PATH, save_best_only=True)
]

# =========================
# Train
# =========================
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks
)

# =========================
# Save class indices
# =========================
with open(os.path.join(MODEL_DIR, "classes.json"), "w") as f:
    json.dump(train_gen.class_indices, f)

print("✅ Training complete")
print("✅ Best model saved at:", MODEL_PATH)
print("✅ Classes saved:", train_gen.class_indices)
