# Beginner Guide

## Part A - Concepts, with examples from this project

**Machine Learning**: a computer learns patterns from examples instead of following hand-written rules. Here it learns from 60,000 labelled digit images.

**Deep Learning**: Machine Learning with many-layered neural networks. Our CNN is a deep-learning model.

**Computer Vision**: making computers understand images. Reading handwriting is a computer-vision task.

**Image classification**: giving a whole image one label. Image of a "7" -> class "7".

**Dataset**: a collection of examples. MNIST and EMNIST are image datasets.

**Features**: the input the model looks at. For a CNN the features are the pixel values.

**Labels**: the correct answers ("7"). The model compares its guesses to labels while learning.

**Pixel**: one tiny square of an image holding a number. Our images have 28 x 28 = 784 pixels.

**Grayscale image**: each pixel is one number from 0 (black) to 255 (white). MNIST: white ink on a black background.

**Image normalization**: dividing pixels by 255 so values are 0.0 - 1.0. Networks train more smoothly on small numbers.

**Image resizing**: the CNN only accepts 28 x 28 images, so every upload is resized. We scale the character itself to about 20 pixels (measured from the training data) and centre it, because that is how MNIST digits are framed. Stretching or squeezing the whole picture would distort the character.

**Training data**: images the model learns from.

**Validation data**: 10 % of the training data, held back. After every epoch we check it to see if the model still improves on images it did not train on; it also drives early stopping.

**Testing data**: a separate official test set (10,000 images for MNIST), used once at the end for honest results.

**CNN (Convolutional Neural Network)**: a network designed for images that looks for small local patterns first and combines them into bigger ones.

**Convolution**: sliding a small window (3 x 3 pixels) over the image and computing a number at each position. It highlights where a particular pattern occurs.

**Filters**: the small windows' learned weights. One filter may detect a vertical stroke, another a curve. Our first layer has 32 filters, the second 64.

**Feature maps**: the output of a filter, a picture showing where its pattern was found.

**ReLU**: an activation function that keeps positive numbers and turns negatives to 0. It lets the network learn non-linear patterns.

**MaxPooling**: shrinks a feature map by keeping the largest value in each 2 x 2 block. The network gets faster and less sensitive to small shifts.

**Flatten**: unrolls the 2-D feature maps into one long list so dense layers can use them.

**Dense layer**: every input connects to every neuron; it combines all detected shapes into a decision. Ours has 128 neurons.

**Dropout**: randomly switches off a share of neurons (25 % or 50 %) during training so the network cannot memorise the training images.

**Softmax**: the last layer. Turns the final scores into probabilities that add up to 100 %, one per character.

**Epoch**: one full pass over the training data. We train up to 15.

**Batch size**: how many images are processed before the weights are updated (128).

**Learning rate**: how big each weight update is (Adam starts at 0.001). Too large and learning is unstable; too small and it is slow.

**Loss function**: a number saying how wrong the predictions are. We use sparse categorical cross-entropy, which fits whole-number labels and many classes.

**Optimizer**: the algorithm that adjusts weights to reduce the loss. We use Adam.

**Overfitting**: memorising the training images and failing on new ones. Sign: training accuracy keeps rising while validation accuracy stalls. We use dropout and early stopping against it. **Underfitting** is the opposite: the model is too simple and both scores stay low.

**Accuracy**: share of test images classified correctly.

**Precision**: when the model says "8", how often it really is an 8.

**Recall**: of all real 8s, how many the model found.

**F1-score**: balances precision and recall in one number. **Macro** averages treat every character equally.

**Confusion matrix**: a table of actual vs predicted characters. Bright squares off the diagonal show mix-ups such as 4 vs 9, or O vs 0 in EMNIST.

**Prediction probability (confidence)**: the model's own estimate. A high value does not guarantee correctness; models can be confidently wrong, especially on images unlike the training data.

## Part B - MNIST vs EMNIST

- **MNIST**: digits 0-9 only. A model trained on MNIST can never output a letter, even if you show it an "A".
- **EMNIST**: same 28 x 28 format with letters. *Balanced* has 47 classes; *Letters* has 26 classes. Many upper/lowercase pairs are merged because they look alike (c/C, o/O, s/S), so a predicted "C" can mean c or C.
- EMNIST files are stored rotated/transposed, so the loader corrects them.

## Part C - File by file

| File | What it does |
|---|---|
| `src/config.py` | Paths, image size, seed, and the registry of datasets with their class lists |
| `dataset_loader.py` | MNIST via Keras; EMNIST download, IDX file reader, orientation fix, label checks |
| `src/preprocessing.py` | `to_model_input` (scale 0-1, add channel) and the train/validation split. Shared by training and prediction |
| `image_preprocessing.py` | Validates uploads; grayscale, invert light backgrounds, Otsu threshold, crop, scale, centre by centre of mass. Reused for the drawing canvas |
| `src/model_architecture.py` | The CNN, with each layer explained |
| `src/training.py` | Seeds and training with early stopping |
| `src/evaluation.py` | Accuracy, precision, recall, F1, confusion matrix, most common mistakes |
| `src/visualization.py` | All charts |
| `train_model.py` | Orchestrates everything and saves model, history, reports, charts, metadata |
| `predict.py` | Loads a saved model and predicts one image; returns top-3 with probabilities |
| `app.py` | Six-page Streamlit app with upload, drawing, batch mode and CSV download |

**Why training and prediction match:** both use `to_model_input` for the final scaling. Training also measures the typical character size in the real dataset and stores it in `metadata.json`; prediction resizes characters to that size, so uploads look like training images.

**Why drawings use a black canvas with white ink:** that is the MNIST style already, so the model sees familiar data. The preprocessing handles the reverse (dark ink on white paper) too.

## Part D - Limitations

- The model may fail on unclear handwriting; different styles and rotated characters hurt accuracy.
- It reads one character. Several characters or a word in one image will not be recognised correctly.
- MNIST supports digits only; EMNIST supports the classes of its split.
- Clean drawings and scans work best; messy photos may need a plain background and good lighting.
- A single-character CNN is not a full handwriting or sentence recognition system. Future work: CRNN with CTC loss, character segmentation, more languages, larger datasets.
