import cv2
from glob import glob
import numpy as np
import os
import pickle
from sklearn.utils import shuffle


def pickle_images_labels():
    """Load all gesture images and their labels from the gestures folder."""
    images_labels = []
    images = glob("gestures/*/*.jpg")
    images.sort()
    for image_path in images:
        label = image_path.split(os.sep)[1]  # folder name is the label
        img = cv2.imread(image_path, 0)
        if img is None:
            print(f"Warning: Could not read {image_path}, skipping.")
            continue
        images_labels.append((np.array(img, dtype=np.uint8), int(label)))
    return images_labels


def save_pickle(data, filename):
    with open(filename, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved {len(data)} items to '{filename}'")


if __name__ == "__main__":
    images_labels = pickle_images_labels()
    images_labels = shuffle(shuffle(shuffle(shuffle(images_labels))))
    images, labels = zip(*images_labels)

    total = len(images)
    print(f"Total images loaded: {total}")

    train_end = int(5 / 6 * total)
    test_end = int(11 / 12 * total)

    save_pickle(list(images[:train_end]), "train_images")
    save_pickle(list(labels[:train_end]), "train_labels")

    save_pickle(list(images[train_end:test_end]), "test_images")
    save_pickle(list(labels[train_end:test_end]), "test_labels")

    save_pickle(list(images[test_end:]), "val_images")
    save_pickle(list(labels[test_end:]), "val_labels")

    print("Dataset split complete.")
    print(f"  Train: {train_end} | Test: {test_end - train_end} | Val: {total - test_end}")
