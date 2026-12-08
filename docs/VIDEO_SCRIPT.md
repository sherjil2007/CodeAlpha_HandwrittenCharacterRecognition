# LinkedIn Video Script (about 4.5 minutes)

Replace **[bracketed]** parts with YOUR real results from `results/<dataset>/metrics.json`. Do not say numbers you have not seen.

---

**1. Introduction (15 s)**
Hi, I'm **[your name]**. For my CodeAlpha Machine Learning internship, Task 3, I built a Handwritten Character Recognition system. You give it a picture of a handwritten character, or draw one, and a neural network tells you what it is.

**2. What is it? (20 s)**
Handwritten character recognition is a computer-vision task: the computer looks at an image and decides which digit or letter it shows. It's the same idea behind reading postal codes or bank cheques.

**3. Objective (15 s)**
My goal was to train a CNN, test it honestly on images it has never seen, and build an app where anyone can try it.

**4. Datasets: MNIST and EMNIST (30 s)**
I started with MNIST: 70,000 handwritten digits, 28 by 28 pixels. Then I extended it to EMNIST, which has the same format but adds letters. The important point is that a model trained on MNIST can only recognise digits. My app always shows which characters the selected model supports. I trained **[models you trained]**.

**5. Preprocessing (30 s)**
Images are converted to grayscale, and pixels are scaled from 0-255 to 0-1. Uploaded pictures are usually dark ink on white paper, but MNIST is white on black, so I invert them when needed, find the character with Otsu thresholding, crop it, scale it to the same size as the training digits and centre it. The same preprocessing is used for training and prediction, and I avoid blurring or rotating, which would damage the character.

**6. What is a CNN? (25 s)**
A Convolutional Neural Network is built for images. Instead of looking at all pixels at once, it slides small filters over the image to find strokes, curves and loops, and combines them into whole characters.

**7. Layers (30 s)**
My model has two convolution layers, with 32 and 64 filters and ReLU activation. After each one, max pooling shrinks the image and keeps the strongest signals, and dropout randomly switches off neurons so the model doesn't just memorise. Then a flatten layer, a dense layer of 128 neurons, and a softmax output that gives a probability for each character.

**8. Training (25 s)**
I used the Adam optimizer and sparse categorical cross-entropy loss. Ten percent of the training data is kept for validation, and early stopping ends training when the validation loss stops improving. I trained for **[N]** epochs.

**9. Evaluation (35 s)**
On the separate test set, the model got **[accuracy]** accuracy, with macro precision **[value]**, recall **[value]** and F1 **[value]**. The confusion matrix shows the most common mistakes were **[e.g. 4 and 9]**. I also looked at training versus validation curves to check for overfitting.

**10. App demo: upload (30 s)**
*(Screen-share.)* The Streamlit app has a dashboard, upload page, drawing page, dataset explorer and performance page. I'll upload an image of a handwritten **[character]**, and you can see what the CNN receives after preprocessing. I click PREDICT CHARACTER and it shows the character with the top three probabilities.

**11. App demo: drawing (25 s)**
Now I'll draw a **[character]** with the mouse and predict. The confidence is the model's own estimate, not a guarantee: a model can be confidently wrong.

**12. Limitations (15 s)**
It reads one character at a time, so words need segmentation, and messy handwriting or rotated characters can fail.

**13. What I learned (20 s)**
I learned how CNNs work, why preprocessing must match between training and prediction, how to read a confusion matrix, and how to build an app around a model.

**14. Conclusion (10 s)**
Thanks to CodeAlpha for this opportunity. The code is on my GitHub, linked below. Thanks for watching!
