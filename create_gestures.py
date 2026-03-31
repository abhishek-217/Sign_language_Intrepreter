import cv2
import numpy as np
import pickle
import os
import sqlite3
import random

IMAGE_X, IMAGE_Y = 50, 50
TOTAL_PICS = 1200


def get_hand_hist():
    with open("hist", "rb") as f:
        hist = pickle.load(f)
    return hist


def init_create_folder_database():
    """Create gestures folder and database if they don't exist."""
    if not os.path.exists("gestures"):
        os.mkdir("gestures")
    if not os.path.exists("gesture_db.db"):
        conn = sqlite3.connect("gesture_db.db")
        create_table_cmd = (
            "CREATE TABLE gesture ("
            "g_id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT UNIQUE,"
            "g_name TEXT NOT NULL)"
        )
        conn.execute(create_table_cmd)
        conn.commit()
        conn.close()


def create_folder(folder_name):
    if not os.path.exists(folder_name):
        os.mkdir(folder_name)


def store_in_db(g_id, g_name):
    conn = sqlite3.connect("gesture_db.db")
    cmd = "INSERT INTO gesture (g_id, g_name) VALUES (?, ?)"
    try:
        conn.execute(cmd, (g_id, g_name))
    except sqlite3.IntegrityError:
        choice = input("g_id already exists. Want to update it? (y/n): ")
        if choice.lower() == 'y':
            conn.execute("UPDATE gesture SET g_name = ? WHERE g_id = ?", (g_name, g_id))
        else:
            print("No changes made.")
            conn.close()
            return
    conn.commit()
    conn.close()


def store_images(g_id):
    hist = get_hand_hist()
    cam = cv2.VideoCapture(1)
    if not cam.read()[0]:
        cam = cv2.VideoCapture(0)

    x, y, w, h = 300, 100, 300, 300
    create_folder("gestures/" + str(g_id))
    pic_no = 0
    flag_start_capturing = False
    frames = 0

    print("Press 'c' to start/stop capturing. Will auto-stop at", TOTAL_PICS, "images.")

    while True:
        ret, img = cam.read()
        if not ret:
            break

        img = cv2.flip(img, 1)
        img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        dst = cv2.calcBackProject([img_hsv], [0, 1], hist, [0, 180, 0, 256], 1)
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
        cv2.filter2D(dst, -1, disc, dst)
        blur = cv2.GaussianBlur(dst, (11, 11), 0)
        blur = cv2.medianBlur(blur, 15)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = cv2.merge((thresh, thresh, thresh))
        thresh = cv2.cvtColor(thresh, cv2.COLOR_BGR2GRAY)
        thresh_roi = thresh[y:y + h, x:x + w]

        contours, _ = cv2.findContours(thresh_roi.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

        if len(contours) > 0:
            contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(contour) > 10000 and frames > 50:
                x1, y1, w1, h1 = cv2.boundingRect(contour)
                pic_no += 1
                save_img = thresh_roi[y1:y1 + h1, x1:x1 + w1]
                if w1 > h1:
                    pad = int((w1 - h1) / 2)
                    save_img = cv2.copyMakeBorder(save_img, pad, pad, 0, 0, cv2.BORDER_CONSTANT, (0, 0, 0))
                elif h1 > w1:
                    pad = int((h1 - w1) / 2)
                    save_img = cv2.copyMakeBorder(save_img, 0, 0, pad, pad, cv2.BORDER_CONSTANT, (0, 0, 0))
                save_img = cv2.resize(save_img, (IMAGE_X, IMAGE_Y))
                if random.randint(0, 10) % 2 == 0:
                    save_img = cv2.flip(save_img, 1)
                cv2.putText(img, "Capturing...", (30, 60), cv2.FONT_HERSHEY_TRIPLEX, 2, (127, 255, 255))
                cv2.imwrite("gestures/" + str(g_id) + "/" + str(pic_no) + ".jpg", save_img)

        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(img, str(pic_no), (30, 400), cv2.FONT_HERSHEY_TRIPLEX, 1.5, (127, 127, 255))
        cv2.imshow("Capturing gesture", img)
        cv2.imshow("Thresh", thresh_roi)

        keypress = cv2.waitKey(1)
        if keypress == ord('c'):
            flag_start_capturing = not flag_start_capturing
            if not flag_start_capturing:
                frames = 0
        if flag_start_capturing:
            frames += 1
        if pic_no >= TOTAL_PICS:
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"Saved {pic_no} images for gesture {g_id}.")


if __name__ == "__main__":
    init_create_folder_database()
    g_id = input("Enter gesture number: ")
    g_name = input("Enter gesture name/letter: ")
    store_in_db(g_id, g_name)
    store_images(g_id)
