import cv2
import os
import random
import numpy as np


def get_image_size():
    """Read one sample image to get dimensions."""
    sample = cv2.imread("gestures/0/100.jpg", 0)
    if sample is None:
        return 50, 50
    return sample.shape  # (height, width)


def display_all_gestures():
    """Display a random sample image from each gesture in a grid (5 per row)."""
    gestures = sorted(os.listdir("gestures/"), key=int)
    image_h, image_w = get_image_size()

    cols_per_row = 5
    rows = (len(gestures) + cols_per_row - 1) // cols_per_row

    full_img = None
    gesture_index = 0

    for i in range(rows):
        col_img = None
        for j in range(cols_per_row):
            if gesture_index < len(gestures):
                g_id = gestures[gesture_index]
                img_path = f"gestures/{g_id}/{random.randint(1, 1200)}.jpg"
                img = cv2.imread(img_path, 0)
                if img is None:
                    img = np.zeros((image_h, image_w), dtype=np.uint8)
            else:
                img = np.zeros((image_h, image_w), dtype=np.uint8)
            gesture_index += 1

            col_img = img if col_img is None else np.hstack((col_img, img))

        full_img = col_img if full_img is None else np.vstack((full_img, col_img))

    cv2.imshow("Gestures", full_img)
    cv2.imwrite("full_img.jpg", full_img)
    print("Gesture grid saved to 'full_img.jpg'. Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    display_all_gestures()
