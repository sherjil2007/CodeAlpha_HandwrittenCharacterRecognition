"""
train_model.py - load a dataset, train the CNN, evaluate it, save everything.

Run with:
    python train_model.py                              # Stage 1: MNIST digits 0-9
    python train_model.py --dataset emnist_balanced    # Stage 2: digits + letters (47 classes)
    python train_model.py --dataset emnist_letters     # Stage 2: letters A-Z (26 classes)

Options:
    --epochs 15        maximum number of epochs (early stopping may stop sooner)
    --augment          add small random rotations / shifts / zooms while training
    --max-train 5000   use only N training images (quick test of the code; NOT for final results)

EMNIST must be downloaded first:  python dataset_loader.py --download emnist_balanced
"""

import argparse
import json
import sys
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # draw charts into files, no pop-up windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from dataset_loader import DatasetNotFoundError, load_dataset  # noqa: E402
from src import visualization as viz  # noqa: E402
from src.config import (  # noqa: E402
    BATCH_SIZE,
    CLASS_NAMES_FILENAME,
    DATASETS,
    DEFAULT_EPOCHS,
    METADATA_FILENAME,
    MODEL_FILENAME,
    RANDOM_STATE,
    model_dir,
    results_dir,
)
from src.evaluation import evaluate_predictions, per_class_scores  # noqa: E402
from src.preprocessing import split_train_validation, to_model_input  # noqa: E402


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train the handwritten character CNN.")
    parser.add_argument("--dataset", default="mnist", choices=list(DATASETS))
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--max-train", type=int, default=None, help="quick test with fewer training images")
    return parser.parse_args()


def class_counts(labels: np.ndarray, n_classes: int):
    return np.bincount(labels, minlength=n_classes).tolist()


def measure_character_size(images: np.ndarray, n_images: int = 5000) -> int:
    """
    Typical size (in pixels) of the character's longer side in the REAL training images.
    Uploads are scaled to this size so they look like the data the CNN learned from.
    """
    sizes = []
    for image in images[:n_images]:
        rows, cols = np.where(image > 64)
        if rows.size:
            sizes.append(max(rows.max() - rows.min() + 1, cols.max() - cols.min() + 1))
    return int(np.median(sizes)) if sizes else 20


def upload_pipeline_check(model, dataset_key, images, labels, n_images=300):
    """
    Sanity check of the UPLOAD pipeline: turn test images into 'dark ink on white paper'
    pictures, send them through image_preprocessing + prediction, and measure accuracy.
    It confirms the preprocessing does not damage characters (it is not an independent test set).
    """
    from predict import predict_image

    rng = np.random.default_rng(RANDOM_STATE)
    chosen = rng.choice(len(images), size=min(n_images, len(images)), replace=False)
    correct = checked = 0
    for index in chosen:
        picture = Image.fromarray(255 - images[index])          # dark ink on white paper
        try:
            result = predict_image(picture, dataset_key, model=model)
        except ValueError:
            continue
        checked += 1
        correct += int(result["label"] == DATASETS[dataset_key]["classes"][labels[index]])
    return {"images_checked": checked, "accuracy": correct / checked if checked else None}


def main() -> None:
    args = parse_arguments()
    key = args.dataset
    info = DATASETS[key]
    out_model, out_results = model_dir(key), results_dir(key)
    plots = out_results / "plots"
    for folder in (out_model, out_results, plots):
        folder.mkdir(parents=True, exist_ok=True)

    import tensorflow as tf
    from src.model_architecture import build_cnn
    from src.training import set_seeds, train_cnn

    set_seeds()

    # ---------------------------------------------------------- 1. data
    print(f"Step 1/6: loading {info['title']} ...")
    try:
        data = load_dataset(key)
    except (DatasetNotFoundError, RuntimeError, ValueError) as error:
        print(f"\nError: {error}")
        sys.exit(1)
    class_names = data.class_names
    x_train_all, y_train_all = data.x_train, data.y_train
    if args.max_train:
        keep = np.random.default_rng(RANDOM_STATE).permutation(len(x_train_all))[: args.max_train]
        x_train_all, y_train_all = x_train_all[keep], y_train_all[keep]
        print(f"  [!] --max-train used: only {len(x_train_all)} training images. Do not report these as final results.")

    x_train, x_val, y_train, y_val = split_train_validation(x_train_all, y_train_all)
    print(f"  image shape      : {x_train.shape[1:]} (grayscale)")
    print(f"  training images  : {len(x_train)}")
    print(f"  validation images: {len(x_val)}  (taken from the training data)")
    print(f"  test images      : {len(data.x_test)}  (separate official test set)")
    print(f"  classes ({len(class_names)})     : {''.join(class_names)}")

    # ----------------------------------------------- 2. preprocess + model
    print("Step 2/6: preprocessing (normalise pixels to 0-1, add channel) and building the CNN ...")
    x_train_in, x_val_in, x_test_in = to_model_input(x_train), to_model_input(x_val), to_model_input(data.x_test)
    model = build_cnn(len(class_names), augment=args.augment)
    summary_lines = []
    model.summary(print_fn=summary_lines.append)
    print("\n".join(summary_lines))

    # ------------------------------------------------------------ 3. train
    print("Step 3/6: training ...")
    history = train_cnn(model, x_train_in, y_train, x_val_in, y_val, epochs=args.epochs, batch_size=args.batch_size)
    epochs_run = len(history["loss"])
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    print(f"  trained {epochs_run} epochs; best validation loss at epoch {best_epoch}")

    # ---------------------------------------------------------- 4. evaluate
    print("Step 4/6: evaluating on the TEST set ...")
    probabilities = model.predict(x_test_in, batch_size=512, verbose=0)
    metrics = evaluate_predictions(data.y_test, probabilities, class_names)
    print(f"  test accuracy : {metrics['accuracy']:.4f}  ({metrics['wrong_predictions']} of {metrics['test_samples']} wrong)")
    print(f"  macro precision / recall / F1: {metrics['precision_macro']:.4f} / {metrics['recall_macro']:.4f} / {metrics['f1_macro']:.4f}")
    if metrics["top_confusions"]:
        pairs = ", ".join(f"{c['true']}->{c['predicted']} ({c['count']})" for c in metrics["top_confusions"][:5])
        print(f"  most common mistakes (true->predicted): {pairs}")

    # ------------------------------------------------------------ 5. save
    print("Step 5/6: saving model and results ...")
    character_box = measure_character_size(data.x_train)
    print(f"  typical character size in the training images: {character_box} px (used for uploads)")
    model.save(out_model / MODEL_FILENAME)
    (out_model / CLASS_NAMES_FILENAME).write_text(json.dumps(class_names), encoding="utf-8")
    (out_model / METADATA_FILENAME).write_text(json.dumps({
        "dataset": key, "title": info["title"], "classes": class_names, "n_classes": len(class_names),
        "trained_at": datetime.now().isoformat(timespec="seconds"), "tensorflow_version": tf.__version__,
        "epochs_run": epochs_run, "best_epoch": best_epoch, "augmentation": args.augment,
        "batch_size": args.batch_size, "subset_training": args.max_train, "random_seed": RANDOM_STATE,
        "parameters": int(model.count_params()), "character_box": character_box,
    }, indent=2), encoding="utf-8")

    pd.DataFrame(history).rename_axis("epoch").reset_index().assign(epoch=lambda d: d["epoch"] + 1) \
        .to_csv(out_results / "training_history.csv", index=False)
    (out_results / "classification_report.txt").write_text(
        f"{info['title']} - classification report on the {metrics['test_samples']} test images\n\n{metrics['report_text']}",
        encoding="utf-8")
    (out_results / "model_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    scores = per_class_scores(data.y_test, metrics["y_pred"], class_names)
    check = upload_pipeline_check(model, key, data.x_test, data.y_test)
    saved_metrics = {k: v for k, v in metrics.items() if k not in ("report_text", "y_pred")}
    saved_metrics.update({"per_class": scores, "upload_pipeline_check": check})
    (out_results / "metrics.json").write_text(json.dumps(saved_metrics, indent=2), encoding="utf-8")

    train_counts, test_counts = class_counts(y_train_all, len(class_names)), class_counts(data.y_test, len(class_names))
    (out_results / "dataset_info.json").write_text(json.dumps({
        "dataset": key, "title": info["title"], "description": info["description"], "source": info["source"],
        "image_shape": [28, 28, 1], "n_classes": len(class_names), "classes": class_names,
        "train_images": int(len(x_train)), "validation_images": int(len(x_val)), "test_images": int(len(data.x_test)),
        "train_class_counts": train_counts, "test_class_counts": test_counts,
        "pixel_min": int(data.x_train.min()), "pixel_max": int(data.x_train.max()),
    }, indent=2), encoding="utf-8")

    sample_idx = np.random.default_rng(RANDOM_STATE).choice(len(data.x_test), size=min(200, len(data.x_test)), replace=False)
    np.savez_compressed(out_results / "samples.npz", images=data.x_test[sample_idx], labels=data.y_test[sample_idx])

    # ----------------------------------------------------------- 6. charts
    print("Step 6/6: creating charts ...")
    confidences = probabilities.max(axis=1)
    wrong = np.where(metrics["y_pred"] != data.y_test)[0][:10]
    right = np.where(metrics["y_pred"] == data.y_test)[0][:10]
    rng_idx = np.random.default_rng(RANDOM_STATE).choice(len(data.x_test), size=min(10, len(data.x_test)), replace=False)

    def predictions_figure(indices, title):
        return viz.plot_predictions(data.x_test[indices], data.y_test[indices], metrics["y_pred"][indices],
                                    confidences[indices], class_names, title)

    charts = {
        "sample_images.png": viz.plot_sample_grid(x_train, y_train, class_names),
        "class_distribution.png": viz.plot_class_distribution(class_names, train_counts, test_counts),
        "pixel_intensity.png": viz.plot_pixel_intensity(x_train[:2000]),
        "example_with_pixels.png": viz.plot_example_with_pixels(x_train[0], class_names[y_train[0]]),
        "accuracy_curve.png": viz.plot_accuracy(history),
        "loss_curve.png": viz.plot_loss(history),
        "confusion_matrix.png": viz.plot_confusion_matrix(metrics["confusion_matrix"], class_names, f"{info['title']} - confusion matrix"),
        "per_class_f1.png": viz.plot_per_class_f1(scores),
        "sample_predictions.png": predictions_figure(rng_idx, "Random test predictions"),
    }
    if len(right):
        charts["correct_predictions.png"] = predictions_figure(right, "Correct predictions")
    if len(wrong):
        charts["incorrect_predictions.png"] = predictions_figure(wrong, "Incorrect predictions")
    for filename, figure in charts.items():
        figure.savefig(plots / filename, dpi=140)
        plt.close(figure)

    print("\n" + "=" * 60)
    print(f"{info['title']}: test accuracy {metrics['accuracy']:.2%} | macro F1 {metrics['f1_macro']:.2%}")
    if check["accuracy"] is not None:
        print(f"Upload-pipeline sanity check: {check['accuracy']:.2%} on {check['images_checked']} test images "
              "re-drawn as dark ink on white paper")
    print(f"Model   : {out_model / MODEL_FILENAME}")
    print(f"Results : {out_results}")
    print("=" * 60)
    print("Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
