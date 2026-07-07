import tensorflow as tf
import keras
from keras import layers
import os

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
DATASET_DIR = "app/datasets/"

train_ds = keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True
)

val_ds = keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

print("\nDetected Class Ordering from Disk: ", train_ds.class_names)

data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2)
])

def build_transfer_model(num_classes=3):
    base_model = keras.applications.MobileNetV3Small(
        input_shape=(128, 128, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    model = keras.Sequential([
        layers.Input(shape=(128, 128, 3)),
        data_augmentation,
        
        base_model,
        
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax")
    ])
    return model

def build_model(num_classes=3):
    model = keras.Sequential([
        layers.Input(shape=(128, 128, 3)),
        data_augmentation,
        layers.Rescaling(1./255),

        layers.Conv2D(32, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])
    return model

# model = build_model(num_classes=3)

# model.compile(
#     optimizer=keras.optimizers.Adam(learning_rate=1e-4),
#     loss="categorical_crossentropy",
#     metrics=["accuracy"]
# )

# model.fit(
#     train_ds,
#     validation_data=val_ds,
#     epochs=35
# )

model = build_transfer_model(num_classes=3)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nTraining the classification head...")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15
)

print("\nUnfreezing base layers for fine-tuning...")
model.layers[1].trainable = True

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

os.makedirs("models", exist_ok=True)
model.save("models/rice_leaf_cnn.keras")
# print("\nTraining complete! Clean model exported.")
print("\nOptimized Transfer Learning Model Exported!")