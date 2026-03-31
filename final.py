import cv2
import pickle
import numpy as np
import os
import sqlite3
import pyttsx3
from threading import Thread
from tensorflow.keras.models import load_model

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# --- Init TTS engine ---
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# --- Load trained model ---
model = load_model('cnn_model_keras2.h5')

# --- Config ---
x, y, w, h = 300, 100, 300, 300
is_voice_on = True


def get_hand_hist():
    with open("hist", "rb") as f:
        return pickle.load(f)


def get_image_size():
    img = cv2.imread('gestures/0/100.jpg', 0)
    if img is None:
        return 50, 50
    return img.shape


image_x, image_y = get_image_size()
hist = get_hand_hist()


# --- Image processing ---

def keras_process_image(img):
    img = cv2.resize(img, (image_x, image_y))
    img = np.array(img, dtype=np.float32)
    img = img.reshape((1, image_x, image_y, 1))
    return img


def keras_predict(image):
    processed = keras_process_image(image)
    pred_probab = model.predict(processed, verbose=0)[0]
    pred_class = int(np.argmax(pred_probab))
    return float(max(pred_probab)), pred_class


def get_pred_text_from_db(pred_class):
    conn = sqlite3.connect("gesture_db.db")
    cursor = conn.execute("SELECT g_name FROM gesture WHERE g_id=?", (pred_class,))
    for row in cursor:
        conn.close()
        return row[0]
    conn.close()
    return ""


def get_pred_from_contour(contour, thresh):
    x1, y1, w1, h1 = cv2.boundingRect(contour)
    save_img = thresh[y1:y1 + h1, x1:x1 + w1]
    if w1 > h1:
        pad = int((w1 - h1) / 2)
        save_img = cv2.copyMakeBorder(save_img, pad, pad, 0, 0, cv2.BORDER_CONSTANT, (0, 0, 0))
    elif h1 > w1:
        pad = int((h1 - w1) / 2)
        save_img = cv2.copyMakeBorder(save_img, 0, 0, pad, pad, cv2.BORDER_CONSTANT, (0, 0, 0))
    pred_probab, pred_class = keras_predict(save_img)
    if pred_probab * 100 > 70:
        return get_pred_text_from_db(pred_class)
    return ""


def get_img_contour_thresh(img):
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
    thresh = thresh[y:y + h, x:x + w]
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    return img, contours, thresh


# --- TTS ---

def say_text(text):
    global is_voice_on
    if not is_voice_on:
        return
    while engine._inLoop:
        pass
    engine.say(text)
    engine.runAndWait()


# --- Operator mapping for calculator ---

OPERATOR_MAP = {
    1: "+", 2: "-", 3: "*", 4: "/",
    5: "%", 6: "**", 7: ">>", 8: "<<",
    9: "&", 0: "|"
}


def get_operator(pred_text):
    try:
        return OPERATOR_MAP.get(int(pred_text), "")
    except (ValueError, TypeError):
        return ""


# --- Modes ---

def calculator_mode(cam):
    global is_voice_on
    flag = {"first": False, "operator": False, "second": False, "clear": False}
    count_same_frames = 0
    first, operator, second = "", "", ""
    pred_text = ""
    calc_text = ""
    info = "Enter first number"
    Thread(target=say_text, args=(info,)).start()
    count_clear_frames = 0

    while True:
        ret, img = cam.read()
        if not ret:
            break
        img = cv2.resize(img, (640, 480))
        img, contours, thresh = get_img_contour_thresh(img)
        old_pred_text = pred_text

        if len(contours) > 0:
            contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(contour) > 10000:
                pred_text = get_pred_from_contour(contour, thresh)
                if old_pred_text == pred_text:
                    count_same_frames += 1
                else:
                    count_same_frames = 0

                if pred_text == "C" and count_same_frames > 5:
                    count_same_frames = 0
                    first, second, operator, pred_text, calc_text = '', '', '', '', ''
                    flag = {k: False for k in flag}
                    info = "Enter first number"
                    Thread(target=say_text, args=(info,)).start()

                elif pred_text == "Best of Luck " and count_same_frames > 15:
                    count_same_frames = 0
                    if flag['clear']:
                        first, second, operator, pred_text, calc_text = '', '', '', '', ''
                        flag = {k: False for k in flag}
                        info = "Enter first number"
                        Thread(target=say_text, args=(info,)).start()
                    elif second != '':
                        flag['second'] = True
                        second = ''
                        flag['clear'] = True
                        try:
                            calc_text += "= " + str(eval(calc_text))
                        except Exception:
                            calc_text = "Invalid operation"
                        if is_voice_on:
                            speech = calc_text
                            for old, new in [('-', ' minus '), ('/', ' divided by '),
                                             ('**', ' to the power '), ('*', ' multiplied by '),
                                             ('%', ' mod '), ('>>', ' right shift '),
                                             ('<<', ' left shift '), ('&', ' bitwise and '),
                                             ('|', ' bitwise or ')]:
                                speech = speech.replace(old, new)
                            Thread(target=say_text, args=(speech,)).start()
                    elif first != '':
                        flag['first'] = True
                        info = "Enter operator"
                        Thread(target=say_text, args=(info,)).start()
                        first = ''

                elif pred_text not in ("Best of Luck ", "") and pred_text.isnumeric():
                    if not flag['first']:
                        if count_same_frames > 15:
                            count_same_frames = 0
                            Thread(target=say_text, args=(pred_text,)).start()
                            first += pred_text
                            calc_text += pred_text
                    elif not flag['operator']:
                        operator = get_operator(pred_text)
                        if count_same_frames > 15:
                            count_same_frames = 0
                            flag['operator'] = True
                            calc_text += operator
                            info = "Enter second number"
                            Thread(target=say_text, args=(info,)).start()
                    elif not flag['second']:
                        if count_same_frames > 15:
                            Thread(target=say_text, args=(pred_text,)).start()
                            second += pred_text
                            calc_text += pred_text
                            count_same_frames = 0

        if count_clear_frames == 30:
            first, second, operator, pred_text, calc_text = '', '', '', '', ''
            flag = {k: False for k in flag}
            info = "Enter first number"
            count_clear_frames = 0

        blackboard = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(blackboard, "Calculator Mode", (100, 50), cv2.FONT_HERSHEY_TRIPLEX, 1.5, (255, 0, 0))
        cv2.putText(blackboard, "Predicted: " + pred_text, (30, 100), cv2.FONT_HERSHEY_TRIPLEX, 1, (255, 255, 0))
        cv2.putText(blackboard, "Operator: " + operator, (30, 140), cv2.FONT_HERSHEY_TRIPLEX, 1, (255, 255, 127))
        cv2.putText(blackboard, calc_text, (30, 240), cv2.FONT_HERSHEY_TRIPLEX, 2, (255, 255, 255))
        cv2.putText(blackboard, info, (30, 440), cv2.FONT_HERSHEY_TRIPLEX, 1, (0, 255, 255))
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        res = np.hstack((img, blackboard))
        cv2.imshow("Recognizing gesture", res)
        cv2.imshow("Thresh", thresh)

        keypress = cv2.waitKey(1)
        if keypress in (ord('q'), ord('t')):
            break
        if keypress == ord('v'):
            is_voice_on = not is_voice_on

    return 1 if keypress == ord('t') else 0


def text_mode(cam):
    global is_voice_on
    text = ""
    word = ""
    count_same_frame = 0

    while True:
        ret, img = cam.read()
        if not ret:
            break
        img = cv2.resize(img, (640, 480))
        img, contours, thresh = get_img_contour_thresh(img)
        old_text = text

        if len(contours) > 0:
            contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(contour) > 10000:
                text = get_pred_from_contour(contour, thresh)
                if old_text == text:
                    count_same_frame += 1
                else:
                    count_same_frame = 0

                if count_same_frame > 20:
                    if len(text) == 1:
                        Thread(target=say_text, args=(text,)).start()
                    word += text
                    word = word.replace('I/Me ', 'I ') if word.startswith('I/Me ') else word
                    word = word.replace('I/Me ', 'me ') if word.endswith('I/Me ') else word
                    count_same_frame = 0

            elif cv2.contourArea(contour) < 1000:
                if word:
                    Thread(target=say_text, args=(word,)).start()
                text, word = "", ""
        else:
            if word:
                Thread(target=say_text, args=(word,)).start()
            text, word = "", ""

        blackboard = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(blackboard, "Text Mode", (200, 50), cv2.FONT_HERSHEY_TRIPLEX, 1.5, (255, 0, 0))
        cv2.putText(blackboard, "Predicted: " + text, (30, 100), cv2.FONT_HERSHEY_TRIPLEX, 1, (255, 255, 0))
        cv2.putText(blackboard, word, (30, 240), cv2.FONT_HERSHEY_TRIPLEX, 2, (255, 255, 255))
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        res = np.hstack((img, blackboard))
        cv2.imshow("Recognizing gesture", res)
        cv2.imshow("Thresh", thresh)

        keypress = cv2.waitKey(1)
        if keypress in (ord('q'), ord('c')):
            break
        if keypress == ord('v'):
            is_voice_on = not is_voice_on

    return 2 if keypress == ord('c') else 0


def recognize():
    cam = cv2.VideoCapture(1)
    if not cam.read()[0]:
        cam = cv2.VideoCapture(0)

    # Warm up the model
    keras_predict(np.zeros((image_x, image_y), dtype=np.uint8))

    mode = 1
    while True:
        if mode == 1:
            mode = text_mode(cam)
        elif mode == 2:
            mode = calculator_mode(cam)
        else:
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    recognize()
