import os
import tensorflow as tf
from tensorflow.keras import layers, models
import pickle

# Environment setup
os.environ["TF_NUM_INTRAOP_THREADS"] = "16"
os.environ["TF_NUM_INTEROP_THREADS"] = "16"

# Constants
IMG_SIZE = (64, 64)
BATCH_SIZE = 32
DATA_PATH = "data_set"

# 1. Load Data
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    label_mode="categorical",
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    label_mode="categorical",
)

# Save class names for main.py
class_names = train_ds.class_names
with open("int_to_class.pkl", "wb") as f:
    pickle.dump(class_names, f)

# 2. Performance Optimization
AUTOTUNE = tf.data.AUTOTUNE
def prepare(ds, shuffle=False):
    ds = ds.cache()
    if shuffle:
        ds = ds.shuffle(buffer_size=1000)
    return ds.prefetch(buffer_size=AUTOTUNE)

train_ds = prepare(train_ds, shuffle=True)
val_ds = prepare(val_ds)

# 3. Model Definition
data_augmentation = tf.keras.Sequential([
  layers.RandomRotation(0.1),
  layers.RandomZoom(0.1),
  layers.RandomTranslation(0.1, 0.1),
])

model = models.Sequential([
    layers.Input(shape=(64, 64, 1)),
    data_augmentation,
    layers.Rescaling(1.0 / 255),
    
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(), # Stabilizes weights
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(512, activation="relu"),
    layers.Dropout(0.5), # Prevents overfitting
    layers.Dense(len(class_names), activation="softmax"),
])

# 4. Optimizer with Learning Rate Decay
lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=0.001,
    decay_steps=1000,
    decay_rate=0.9
)
optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

model.compile(
    optimizer=optimizer,
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# 5. Callbacks
# Combine everything here: Checkpoint saves the BEST model, EarlyStopping stops if progress stalls.
my_callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("vatteluthu_model.keras", monitor='val_accuracy', save_best_only=True)
]

# 6. SINGLE Training Call
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=150, 
    callbacks=my_callbacks
)