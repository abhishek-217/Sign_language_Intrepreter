import cv2
import os

GESTURES_FOLDER = "gestures"
TOTAL_ORIGINAL = 1200


def flip_images():
    """
    Create a horizontally flipped copy of each gesture image.
    Original images: 1.jpg to 1200.jpg
    Flipped images:  1201.jpg to 2400.jpg
    """
    for g_id in os.listdir(GESTURES_FOLDER):
        gesture_path = os.path.join(GESTURES_FOLDER, g_id)
        if not os.path.isdir(gesture_path):
            continue
        print(f"Flipping images for gesture: {g_id}")
        for i in range(TOTAL_ORIGINAL):
            original_path = os.path.join(gesture_path, f"{i + 1}.jpg")
            flipped_path = os.path.join(gesture_path, f"{i + 1 + TOTAL_ORIGINAL}.jpg")
            img = cv2.imread(original_path, 0)
            if img is None:
                print(f"  Warning: Could not read {original_path}, skipping.")
                continue
            img_flipped = cv2.flip(img, 1)
            cv2.imwrite(flipped_path, img_flipped)
    print("Done flipping all images.")


if __name__ == "__main__":
    flip_images()
