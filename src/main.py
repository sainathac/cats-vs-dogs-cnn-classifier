import os
import random
import zipfile

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator


DATASET_URL = "https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip"
IMAGE_SIZE = (150, 150)
BATCH_SIZE = 32


def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def prepare_dataset():
    zip_path = tf.keras.utils.get_file(
        "cats_and_dogs_filtered.zip",
        origin=DATASET_URL,
        extract=False,
    )

    base_dir = os.path.join(os.path.dirname(zip_path), "cats_and_dogs_filtered")
    if not os.path.exists(base_dir):
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(os.path.dirname(zip_path))

    return os.path.join(base_dir, "train"), os.path.join(base_dir, "validation")


def create_generators(train_dir, validation_dir):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    validation_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
    )

    validation_generator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
    )

    return train_generator, validation_generator


def build_model():
    model = models.Sequential(
        [
            layers.Conv2D(32, (3, 3), activation="relu", input_shape=(150, 150, 3)),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(512, activation="relu"),
            layers.Dense(2, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=optimizers.SGD(learning_rate=0.01, momentum=0.9),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def preprocess_image(image_path):
    img = image.load_img(image_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    return np.expand_dims(img_array, axis=0)


def predict_image_class(image_path, model, index_to_class):
    img_array = preprocess_image(image_path)
    predictions = model.predict(img_array)
    class_index = int(np.argmax(predictions[0]))
    class_label = index_to_class[class_index]
    probability = float(predictions[0][class_index])
    return class_label, probability


def main():
    set_seeds()

    train_dir, validation_dir = prepare_dataset()
    train_generator, validation_generator = create_generators(train_dir, validation_dir)

    model = build_model()
    model.summary()

    model.fit(
        train_generator,
        epochs=20,
        validation_data=validation_generator,
    )

    validation_loss, validation_accuracy = model.evaluate(validation_generator)
    print(f"Validation Loss:     {validation_loss:.4f}")
    print(f"Validation Accuracy: {validation_accuracy:.4f}")

    index_to_class = {value: key for key, value in train_generator.class_indices.items()}
    print("Class mapping:", index_to_class)

    # Example:
    # label, probability = predict_image_class("cat_or_dog.jpg", model, index_to_class)
    # print(f"Predicted class: {label} ({probability:.2%})")


if __name__ == "__main__":
    main()
