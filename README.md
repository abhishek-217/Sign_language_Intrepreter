# Sign Language Interpreter using Deep Learning



## Requirements

- Python 3.11 or above
- A webcam

---

## Installation

Install all required packages:

```bash
pip install -r requirements.txt
```

For GPU support:

```bash
pip install -r requirements_gpu.txt
```

---

## How to Run (Step by Step)

Follow these steps in order the first time you set up the project.

---

### Step 1 — Set your hand histogram

This teaches the app what your hand looks like under your lighting conditions.

```bash
python set_hand_histogram.py
```

- Place your hand inside the green squares on screen.
- Press **`c`** to capture the histogram.
- Press **`s`** to save and exit.

This creates a file called `hist` in the project folder.

> You can skip this step and use the pre-saved `hist` file included in the project.

---

### Step 2 — Create gesture images

Record images of your hand for each sign you want to train.

```bash
python create_gestures.py
```

- Enter a gesture number (e.g. `0`) and a name (e.g. `A`).
- Press **`c`** to start capturing. The app will save 1200 images automatically.
- Repeat for each gesture you want to add.

> You can skip this step if you already have the `gestures/` folder with images.

---

### Step 3 — Add flipped copies of each gesture

This doubles your dataset by adding mirror images, which improves accuracy.

```bash
python Rotate_images.py
```

---

### Step 4 — Split images into train/test/validation sets

```bash
python load_images.py
```

This creates the following files: `train_images`, `train_labels`, `test_images`, `test_labels`, `val_images`, `val_labels`.

---

### Step 5 — (Optional) View all gestures

Preview one image from each gesture in a grid.

```bash
python display_gestures.py
```

---

### Step 6 — Train the model

```bash
python cnn_model_train.py
```

- Trains for 15 epochs.
- Saves the best model to `cnn_model_keras2.h5` automatically.

---

### Step 7 — Run the interpreter

```bash
python final.py
```

Hold your hand in the green rectangle on screen. The app will recognise your gesture and speak it aloud.

**Keyboard shortcuts while running:**

| Key | Action |
|-----|--------|
| `v` | Toggle voice on/off |
| `c` | Switch to Calculator mode |
| `t` | Switch to Text mode |
| `q` | Quit |

---

## Project Structure

```
sign_language_interpreter/
│
├── set_hand_histogram.py   # Step 1 - capture hand colour histogram
├── create_gestures.py      # Step 2 - record gesture images via webcam
├── Rotate_images.py        # Step 3 - create flipped copies of images
├── load_images.py          # Step 4 - split images into train/val/test sets
├── display_gestures.py     # Step 5 - preview all gesture images
├── cnn_model_train.py      # Step 6 - train the CNN model
├── final.py                # Step 7 - run the live interpreter
│
├── hist                    # saved hand histogram (created in Step 1)
├── gesture_db.db           # SQLite database of gesture labels
├── cnn_model_keras2.h5     # trained model (created in Step 6)
│
├── gestures/               # gesture images folder (created in Step 2)
│   ├── 0/                  # images for gesture 0
│   ├── 1/                  # images for gesture 1
│   └── ...
│
├── requirements.txt        # CPU dependencies
└── requirements_gpu.txt    # GPU dependencies
```

---

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- pyttsx3 (text-to-speech)
- SQLite

---

## Citation

```
@misc{shuklaSignLanguageInterpreter2025,
  title        = {Sign Language Interpreter Using Deep Learning},
  author       = {Shukla, Manish and Gupta, Harsh and Sharma, Ashish},
  year         = 2025,
  howpublished = {\url{https://doi.org/10.21203/rs.3.rs-7465375/v1}},
  note         = {Preprint posted on Research Square (Version 1). Licensed under CC BY 4.0},
}
```
