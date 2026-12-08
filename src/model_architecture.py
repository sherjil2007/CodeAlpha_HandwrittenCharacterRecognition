"""
model_architecture.py - the CNN, explained layer by layer.

Input   (28, 28, 1)   one grayscale image, pixels 0-1

Conv2D 32 filters 3x3 + ReLU
        Slides 32 small "pattern detectors" over the image. Early filters find edges and strokes.
MaxPooling 2x2
        Keeps the strongest response in every 2x2 area: halves the size, keeps the important
        patterns, and makes the network tolerant to small shifts.
Dropout 0.25
        Randomly switches off 25 % of the units while training so the network cannot just memorise.
Conv2D 64 filters 3x3 + ReLU
        Combines edges into bigger shapes: curves, loops, corners.
MaxPooling 2x2 + Dropout 0.25
Flatten
        Turns the 2-D feature maps into one long list of numbers.
Dense 128 + ReLU
        A normal neural layer that combines all detected shapes.
Dropout 0.5
Dense (n_classes) + Softmax
        One output per character; softmax turns them into probabilities that add up to 100 %.
"""

from src.config import INPUT_SHAPE


def build_cnn(num_classes: int, augment: bool = False):
    """
    Build and compile the CNN for `num_classes` characters.

    augment=True adds a few small random rotations / shifts / zooms during TRAINING only
    (they are switched off automatically when predicting).
    """
    from tensorflow.keras import layers, models, optimizers

    stack = [layers.Input(shape=INPUT_SHAPE)]
    if augment:
        stack += [layers.RandomRotation(0.08), layers.RandomTranslation(0.08, 0.08), layers.RandomZoom(0.1)]
    stack += [
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ]
    model = models.Sequential(stack, name="handwritten_character_cnn")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",   # labels are whole numbers 0..n-1
        metrics=["accuracy"],
    )
    return model
