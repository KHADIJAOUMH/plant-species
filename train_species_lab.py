import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

IMG_SIZE = 160
BATCH_SIZE = 32

FAST_LAB_MODE = True

BASE_EPOCHS = 5
HEAD_EPOCHS = 4
FINETUNE_EPOCHS = 3

if FAST_LAB_MODE:
    splits = [
        "train[:40%]",
        "train[40%:55%]",
        "train[55%:70%]"
    ]
else:
    splits = [
        "train[:65%]",
        "train[65%:82%]",
        "train[82%:]"
    ]

(ds_train, ds_val, ds_test), ds_info = tfds.load(
    "tf_flowers",
    split=splits,
    with_info=True,
    as_supervised=True
)

class_names = ds_info.features["label"].names
num_classes = len(class_names)

print("Species:", class_names)
print("Number of classes:", num_classes)
print("Training images:", len(ds_train))
print("Validation images:", len(ds_val))
print("Test images:", len(ds_test))


# TODO 1: Class balance analysis

class_counts = np.zeros(num_classes, dtype=int)

for image, label in ds_train:
    class_counts[int(label.numpy())] += 1

print("\nTraining Class Distribution:")

for name, count in zip(class_names, class_counts):
    print(f"{name}: {count} images")

plt.figure(figsize=(8, 5))

plt.bar(class_names, class_counts, color="seagreen")

plt.title("Training Dataset Class Distribution")
plt.xlabel("Plant Species")
plt.ylabel("Number of Images")

plt.tight_layout()
plt.savefig("class_distribution.png")
plt.close()

# TODO 2: Data augmentation

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.15)
], name="augmentation")

def prep_base(image, label):
    image = tf.image.resize(
        image, (IMG_SIZE, IMG_SIZE)
    )

    image = tf.cast(image, tf.float32)

    return image, label


# TODO 3: Apply data augmentation

def prep_train(image, label):
    image = tf.image.resize(
        image, (IMG_SIZE, IMG_SIZE)
    )

    image = tf.cast(image, tf.float32)

    image = data_augmentation(
        image, training=True
    )

    return image, label

train_ds = (
    ds_train
    .map(prep_train, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(500)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

val_ds = (
    ds_val
    .map(prep_base, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

test_ds = (
    ds_test
    .map(prep_base, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

print("\nData preparation completed")

for images, labels in train_ds.take(1):
    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)

for image, label in ds_train.take(1):

    image = tf.image.resize(
        image, (IMG_SIZE, IMG_SIZE)
    )

    plt.figure(figsize=(12, 6))

    plt.subplot(2, 4, 1)
    plt.imshow(tf.cast(image, tf.uint8).numpy())
    plt.title("Original")
    plt.axis("off")

    for i in range(7):

        augmented = data_augmentation(
            image, training=True
        )

        plt.subplot(2, 4, i + 2)

        plt.imshow(
            np.clip(augmented.numpy(), 0, 255).astype("uint8")
        )

        plt.title(f"Augmentation {i + 1}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("data_augmentation.png")
    plt.close()

# TODO 4: Baseline CNN architecture

def build_baseline_cnn(input_shape, n_classes):

    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)

    for filters in [32, 64, 128]:

        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=3,
            activation="relu",
            padding="same"
        )(x)

        x = tf.keras.layers.BatchNormalization()(x)

        x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(
        n_classes,
        activation="softmax"
    )(x)

    return tf.keras.Model(
        inputs,
        outputs,
        name="baseline_cnn"
    )

# TODO 5: Model evaluation

def evaluate_on_test(model, dataset, labels):

    y_true = []
    y_pred = []

    for x_batch, y_batch in dataset:

        probs = model.predict(x_batch, verbose=0)

        y_true.extend(y_batch.numpy().tolist())

        y_pred.extend(
            np.argmax(probs, axis=1).tolist()
        )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(labels)))
    )

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        target_names=labels,
        digits=3,
        zero_division=0
    ))

    acc = float(
        np.mean(np.array(y_true) == np.array(y_pred))
    )

    print(f"Test Accuracy: {acc:.2%}")

    return acc

print("\n========== BASELINE CNN ==========")

t0 = time.time()

baseline_model = build_baseline_cnn(
    (IMG_SIZE, IMG_SIZE, 3),
    num_classes
)

baseline_model.summary()

baseline_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

baseline_history = baseline_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=BASE_EPOCHS,
    verbose=1
)

baseline_time = time.time() - t0

print(f"\nTraining Time: {baseline_time:.1f}s")

baseline_test_acc = evaluate_on_test(
    baseline_model,
    test_ds,
    class_names
)

# Architecture 2: MobileNetV2

def build_mobilenet_model(input_shape, n_classes):

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.Rescaling(
        1.0 / 127.5,
        offset=-1.0
    )(inputs)

    x = base_model(x, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.25)(x)

    outputs = tf.keras.layers.Dense(
        n_classes,
        activation="softmax"
    )(x)

    model = tf.keras.Model(
        inputs,
        outputs,
        name="mobilenet_v2"
    )

    return model, base_model

print("\n========== MOBILENETV2 ==========")

t1 = time.time()

mobilenet_model, base_model = build_mobilenet_model(
    (IMG_SIZE, IMG_SIZE, 3),
    num_classes
)

mobilenet_model.summary()

mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nTraining classification head...")

head_history = mobilenet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=HEAD_EPOCHS,
    verbose=1
)

# TODO 6: Fine-tuning

print("\n========== FINE-TUNING ==========")

base_model.trainable = True

# Freeze all layers except the last 25
for layer in base_model.layers[:-25]:
    layer.trainable = False

for layer in base_model.layers[-25:]:
    layer.trainable = True

print("Total base layers:", len(base_model.layers))

print(
    "Trainable base layers:",
    sum(layer.trainable for layer in base_model.layers)
)

print(
    "Frozen base layers:",
    sum(not layer.trainable for layer in base_model.layers)
)

mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

fine_history = mobilenet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINETUNE_EPOCHS,
    verbose=1
)

mobilenet_time = time.time() - t1

print(
    f"\nMobileNetV2 Training Time: {mobilenet_time:.1f}s"
)

print("\n========== MOBILENETV2 EVALUATION ==========")

mobilenet_test_acc = evaluate_on_test(
    mobilenet_model,
    test_ds,
    class_names
)

print("\n========== MODEL COMPARISON ==========")

print(
    f"Baseline CNN Accuracy: {baseline_test_acc:.2%}"
)

print(
    f"MobileNetV2 Accuracy: {mobilenet_test_acc:.2%}"
)

print(
    f"Baseline CNN Training Time: {baseline_time:.1f}s"
)

print(
    f"MobileNetV2 Training Time: {mobilenet_time:.1f}s"
)

models = ["Baseline CNN", "MobileNetV2"]

accuracies = [
    baseline_test_acc * 100,
    mobilenet_test_acc * 100
]

plt.figure(figsize=(8, 5))

bars = plt.bar(
    models,
    accuracies,
    color=["steelblue", "seagreen"]
)

plt.bar_label(bars, fmt="%.2f%%")

plt.title("Model Accuracy Comparison")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 110)

plt.tight_layout()
plt.savefig("model_comparison.png")
plt.close()

# Select the best model

if mobilenet_test_acc >= baseline_test_acc:
    best_model = mobilenet_model
else:
    best_model = baseline_model

best_model.save(
    "best_plant_species_model.keras"
)

with open(
    "species_labels.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(class_names, f, indent=2)

print("\n========== MODEL SAVED ==========")

print(f"Best model: {best_model.name}")

print("Saved: best_plant_species_model.keras")

print("Saved: species_labels.json")