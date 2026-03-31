import numpy as np
import pickle
import cv2
import os
from glob import glob

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras import optimizers

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


def get_image_size():
    """Read a sample image to get input dimensions."""
    img = cv2.imread('gestures/1/100.jpg', 0)
    if img is None:
        raise FileNotFoundError("Could not find gestures/1/100.jpg. Run create_gestures.py first.")
    return img.shape  # (height, width)


def get_num_of_classes():
    return len(glob('gestures/*'))


image_x, image_y = get_image_size()


def cnn_model():
    num_of_classes = get_num_of_classes()
    model = Sequential([
        Conv2D(16, (2, 2), input_shape=(image_x, image_y, 1), activation='relu'),
        MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='same'),

        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(3, 3), strides=(3, 3), padding='same'),

        Conv2D(64, (5, 5), activation='relu'),
        MaxPooling2D(pool_size=(5, 5), strides=(5, 5), padding='same'),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.2),
        Dense(num_of_classes, activation='softmax'),
    ])

    sgd = optimizers.SGD(learning_rate=1e-2)
    model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])

    checkpoint = ModelCheckpoint(
        "cnn_model_keras2.h5",
        monitor='val_accuracy',
        verbose=1,
        save_best_only=True,
        mode='max'
    )
    return model, [checkpoint]


def load_pickle(filename):
    with open(filename, "rb") as f:
        return np.array(pickle.load(f))


def train():
    train_images = load_pickle("train_images")
    train_labels = load_pickle("train_labels").astype(np.int32)
    val_images = load_pickle("val_images")
    val_labels = load_pickle("val_labels").astype(np.int32)

    train_images = train_images.reshape((train_images.shape[0], image_x, image_y, 1))
    val_images = val_images.reshape((val_images.shape[0], image_x, image_y, 1))
    train_labels = to_categorical(train_labels)
    val_labels = to_categorical(val_labels)

    model, callbacks = cnn_model()
    model.summary()
    model.fit(
        train_images, train_labels,
        validation_data=(val_images, val_labels),
        epochs=15,
        batch_size=500,
        callbacks=callbacks
    )

    scores = model.evaluate(val_images, val_labels, verbose=0)
    print(f"Validation Accuracy: {scores[1] * 100:.2f}%")
    print(f"CNN Error: {100 - scores[1] * 100:.2f}%")


if __name__ == "__main__":
    train()
    keras.backend.clear_session()
