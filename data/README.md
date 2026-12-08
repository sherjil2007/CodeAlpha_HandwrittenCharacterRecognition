# Datasets

Nothing in this folder is uploaded to GitHub (the files are large).

## Stage 1 - MNIST (digits 0-9)

- 70,000 handwritten digits: 60,000 training + 10,000 test images, 28 x 28 grayscale, 10 classes
- Source: http://yann.lecun.com/exdb/mnist/ (Yann LeCun, Corinna Cortes, Christopher Burges)
- **Automatic**: `python train_model.py` downloads it through Keras (about 11 MB, internet needed once). It is cached by Keras in your user folder (`~/.keras/datasets`).

## Stage 2 - EMNIST (digits and letters)

EMNIST (Cohen, Afshar, Tapson, van Schaik, 2017) extends MNIST to letters, in the same 28 x 28 format.
Source: https://www.nist.gov/itl/products-and-services/emnist-dataset

| Split | Classes | Train / test images | Notes |
|---|---|---|---|
| Balanced (`emnist_balanced`) | 47 | 112,800 / 18,800 | digits, A-Z, plus lowercase a b d e f g h n q r t; other lowercase letters are merged with their capitals |
| Letters (`emnist_letters`) | 26 | 124,800 / 20,800 | letters only, upper and lower case merged |

**Automatic download** (about 560 MB zip; the script keeps only the files of the split you choose):

    python dataset_loader.py --download emnist_balanced

**Manual download**: get the "Matlab/Binary format" `gzip.zip` from the NIST page, unzip it, and copy these four files into `data/emnist/`:

    emnist-balanced-train-images-idx3-ubyte.gz
    emnist-balanced-train-labels-idx1-ubyte.gz
    emnist-balanced-test-images-idx3-ubyte.gz
    emnist-balanced-test-labels-idx1-ubyte.gz

(replace `balanced` with `letters` for the letters split).

## MNIST vs EMNIST

MNIST contains only the digits 0-9, so a model trained on it can never output a letter. EMNIST adds letters, so a model trained on it can recognise the characters of its split. EMNIST images are stored rotated/transposed; `dataset_loader.py` corrects this so they match MNIST orientation.

## Image format

28 x 28 pixels, 1 grayscale channel, 0 = black background, 255 = white ink. The CNN receives pixel values divided by 255 (0.0 - 1.0).
