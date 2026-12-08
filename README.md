# AI Handwritten Character Recognition System

A Convolutional Neural Network (CNN) that recognises handwritten digits and characters from uploaded or drawn images, with an interactive Streamlit app.

> **Which characters can it recognise?** It depends on the model you train. The **MNIST model recognises digits 0-9 only**. The **EMNIST models** add letters. The app always shows what the selected model supports. This is a single-character classifier, not a full handwriting recognition system.

## Internship information

| | |
|---|---|
| Internship | CodeAlpha Machine Learning Internship |
| Task | Task 3 - Handwritten Character Recognition |
| Domain | Machine Learning / Deep Learning / Computer Vision |
| Language | Python 3 (3.10 - 3.12 recommended for TensorFlow) |

## Objective

Train a CNN on public handwriting datasets, evaluate it honestly on a separate test set, and use it to predict characters from new images that were not part of the training data.

## Two stages

| Stage | Command | Dataset | Classes |
|---|---|---|---|
| 1 | `python train_model.py` | MNIST | 10 digits (0-9) |
| 2 | `python train_model.py --dataset emnist_balanced` | EMNIST Balanced | 47: digits, A-Z, lowercase a b d e f g h n q r t |
| 2 (alt.) | `python train_model.py --dataset emnist_letters` | EMNIST Letters | 26: A-Z (upper/lower case merged) |

You can train any or all of them; the app lets you switch models in the sidebar.

## Features

- CNN built and trained with TensorFlow/Keras, with validation data and early stopping
- Image preprocessing that makes photos and drawings look like the training data (grayscale, background inversion, Otsu thresholding, crop, scale, centre by centre of mass, normalise) - **shared code paths for training and prediction**
- Upload PNG/JPG/JPEG, **draw with the mouse**, or predict a **batch** and download a CSV
- Top-3 predictions with probabilities (model estimates, not guarantees)
- Dataset explorer, full evaluation (accuracy, precision, recall, F1, confusion matrix, training curves, correct/incorrect examples)
- Validation: unsupported type, empty file, corrupted file, tiny/huge image, blank image, missing model
- Session prediction history and model comparison table

## Technologies

| Library | Purpose |
|---|---|
| TensorFlow / Keras | build, train, save and load the CNN |
| NumPy | image arrays and maths |
| Pandas | tables, CSV |
| Matplotlib, Seaborn | charts |
| Scikit-learn | metrics and the train/validation split |
| Pillow | image loading and resizing (OpenCV is not needed) |
| Streamlit + streamlit-drawable-canvas | web app and drawing canvas |

## CNN architecture

```
Input 28x28x1
-> Conv2D(32, 3x3, ReLU) -> MaxPooling(2x2) -> Dropout(0.25)
-> Conv2D(64, 3x3, ReLU) -> MaxPooling(2x2) -> Dropout(0.25)
-> Flatten -> Dense(128, ReLU) -> Dropout(0.5)
-> Dense(n_classes, Softmax)
```
Adam optimizer, sparse categorical cross-entropy loss, accuracy metric, batch size 128, up to 15 epochs, early stopping (patience 4) on validation loss, seed 42.

## Dataset information

- **MNIST** - 70,000 digits (60,000 train, 10,000 test). http://yann.lecun.com/exdb/mnist/
- **EMNIST** - same 28x28 format with letters. https://www.nist.gov/itl/products-and-services/emnist-dataset
- 10% of the training set is used for validation; the official test set is used only for the final evaluation.

Details and download steps: [`data/README.md`](data/README.md).

## Project structure

```
CodeAlpha_HandwrittenCharacterRecognition/
├── app.py                 Streamlit app (6 pages)
├── train_model.py         train + evaluate + save
├── predict.py             load a model and predict one image
├── image_preprocessing.py upload / drawing -> 28x28 CNN input
├── dataset_loader.py      MNIST / EMNIST loading and download
├── requirements.txt
├── data/README.md         dataset instructions
├── models/<dataset>/      handwritten_character_model.keras, class_names.json, metadata.json
├── results/<dataset>/     metrics.json, training_history.csv, classification_report.txt, plots/
├── src/                   config, preprocessing, model_architecture, training, evaluation, visualization
├── notebooks/exploratory_data_analysis.ipynb
├── docs/                  beginner guide, video script, GitHub guide
└── screenshots/
```
Models are saved per dataset (for example `models/mnist/handwritten_character_model.keras`) so the digit and character models do not overwrite each other.

## Installation (Windows)

```bash
python -m venv venv
venv\Scripts\activate            # CMD
.\venv\Scripts\Activate.ps1      # PowerShell
pip install -r requirements.txt
```
If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## Train

```bash
python train_model.py                                  # MNIST (downloads ~11 MB automatically)
python dataset_loader.py --download emnist_balanced    # optional, ~560 MB
python train_model.py --dataset emnist_balanced
```
Training takes a few minutes for MNIST on a normal CPU, longer for EMNIST. Use `--max-train 5000` for a very quick test of the code (not for final results) and `--augment` to add small random rotations/shifts/zooms.

## Run the app

```bash
streamlit run app.py
```

## Use the app

- **Image Upload & Prediction**: upload an image with ONE character -> view "what the CNN sees" -> **PREDICT CHARACTER**. Dark ink on light paper or light ink on dark both work.
- **Draw Your Character**: draw large and centred with the mouse -> **PREDICT CHARACTER**; **Clear canvas** to start again.
- Other pages: Home, Dataset Explorer, Model Performance, About.

If the canvas does not load, install a compatible Streamlit: `pip install streamlit==1.38.0`.

## Evaluation

Metrics (accuracy, precision, recall, F1 - macro and weighted), confusion matrix, per-class F1, training/validation curves, correct and incorrect examples and the classification report are generated by training in `results/<dataset>/` and shown on the Model Performance page. The training script also runs an **upload-pipeline sanity check**: test images are re-drawn as dark ink on white paper and sent through the same preprocessing as uploads; a result far below the test accuracy would reveal a preprocessing mismatch.

**Actual model performance** is not written here in advance. After training, copy your numbers:

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| *(fill in from results/&lt;dataset&gt;/metrics.json)* | | | | |

## Screenshots

| Home | Dataset samples |
|---|---|
| ![Home](screenshots/01_home_dashboard.png) | ![Samples](screenshots/02_dataset_sample_images.png) |

| Training curves | Confusion matrix |
|---|---|
| ![Curves](screenshots/04_cnn_training_graphs.png) | ![CM](screenshots/05_confusion_matrix.png) |

| Prediction result | Drawing canvas |
|---|---|
| ![Prediction](screenshots/07_prediction_result.png) | ![Canvas](screenshots/08_drawing_canvas.png) |

## Limitations

- Unclear handwriting and unusual styles can be misread; rotated characters reduce accuracy
- One character per image: words or several characters are not segmented
- MNIST model: digits only. EMNIST: only the classes of the chosen split, with merged upper/lower case for many letters
- Real photos (shadows, textured paper, thin pens) differ from the clean training data; the preprocessing helps but cannot fix everything
- Confidence scores can be high for wrong answers

## Future improvements

Word and sentence recognition (CRNN + CTC), character segmentation, multiple languages, stronger augmentation, larger and more diverse datasets, hyperparameter tuning.

## Author

*Syed Sherjil Shah* - CodeAlpha Machine Learning Intern
