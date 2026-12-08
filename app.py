"""
app.py - AI Handwritten Character Recognition System (Streamlit web app).

Start it with:   streamlit run app.py

The app only LOADS models trained by train_model.py. Pick the model in the sidebar:
the app always shows exactly which characters that model can recognise.
"""

import json
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from image_preprocessing import ImageValidationError
from predict import (
    ModelNotFoundError,
    available_models,
    load_metadata,
    load_model,
    predict_preprocessed,
    preprocess_drawing,
    preprocess_upload,
)
from src import visualization as viz
from src.config import ALLOWED_EXTENSIONS, DATASETS, MAX_UPLOAD_MB, results_dir

try:  # the drawing component is an extra package (see requirements.txt)
    from streamlit_drawable_canvas import st_canvas
except Exception:  # pragma: no cover
    st_canvas = None

APP_TITLE = "AI Handwritten Character Recognition System"
PAGES = ["Home Dashboard", "Image Upload & Prediction", "Draw Your Character",
         "Dataset Explorer", "Model Performance", "About Project"]

st.set_page_config(page_title=APP_TITLE, page_icon="✍️", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1200px;}
      .hero {background: linear-gradient(120deg, #2f4858 0%, #33658a 100%); color: #ffffff;
             padding: 1.6rem 1.8rem; border-radius: 12px; margin-bottom: 1.2rem;}
      .hero h1 {color: #ffffff; font-size: 1.9rem; margin: 0 0 .35rem 0; padding: 0;}
      .hero p {color: #d9e4ec; margin: 0;}
      .card {background: #eef3f4; border: 1px solid #d8e2e4; border-radius: 10px; padding: .9rem 1.1rem; height: 100%;}
      .card .label {color: #566b73; font-size: .82rem; margin-bottom: .15rem;}
      .card .value {color: #2f4858; font-size: 1.5rem; font-weight: 700; line-height: 1.25;}
      .card .note {color: #70838a; font-size: .78rem; margin-top: .15rem;}
      .chip {display: inline-block; padding: .15rem .55rem; margin: .12rem; border-radius: 6px; background: #33658a;
             color: #ffffff; font-size: .9rem; font-weight: 600;}
      .result {border-radius: 12px; padding: 1.2rem 1.5rem; background: #eef3f4; border-left: 10px solid #d1495b;
               color: #2f4858; text-align: center;}
      .result .big {font-size: 5rem; font-weight: 800; line-height: 1.1;}
      .result .small {color: #566b73; font-size: .9rem;}
      .app-footer {text-align: center; color: #70838a; font-size: .82rem; margin-top: 2.2rem;
                   padding-top: .8rem; border-top: 1px solid #d8e2e4;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ loaders
@st.cache_data(show_spinner=False)
def read_json(path_text: str):
    try:
        with open(path_text, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def read_text(path_text: str):
    try:
        with open(path_text, "r", encoding="utf-8") as handle:
            return handle.read()
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def read_history(path_text: str):
    try:
        return pd.read_csv(path_text)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def read_samples(path_text: str):
    try:
        data = np.load(path_text)
        return data["images"], data["labels"]
    except FileNotFoundError:
        return None, None


@st.cache_resource(show_spinner="Loading model ...")
def get_model(dataset: str):
    return load_model(dataset)


def result_path(dataset: str, filename: str) -> str:
    return str(results_dir(dataset) / filename)


# --------------------------------------------------------------- UI helpers
def show_figure(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def card(label: str, value: str, note: str = ""):
    note_html = f'<div class="note">{note}</div>' if note else ""
    st.markdown(f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div>{note_html}</div>',
                unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def chips(items):
    st.markdown("".join(f'<span class="chip">{item}</span>' for item in items), unsafe_allow_html=True)


def supported_banner(dataset: str):
    """Always tell the user what the selected model can and cannot recognise."""
    info = DATASETS[dataset]
    st.info(f"**Selected model: {info['title']}** - recognises: {info['short']}. "
            + ("It cannot recognise letters." if dataset == "mnist" else
               "Characters outside this list cannot be recognised."))


def footer():
    st.markdown('<div class="app-footer">Developed for educational purposes as part of the CodeAlpha Machine '
                "Learning Internship. A single-character classifier, not a full handwriting recognition system.</div>",
                unsafe_allow_html=True)


def needs_training():
    st.error("No trained model found.")
    st.markdown("Train the CNN first, then reload this page:")
    st.code("python train_model.py                              # digits (MNIST)\n"
            "python dataset_loader.py --download emnist_balanced   # optional: letters\n"
            "python train_model.py --dataset emnist_balanced", language="bash")


def prediction_card(result: dict):
    """Large result card + top-3 table and chart + preprocessing note."""
    label, confidence = result["label"], result["confidence"]
    left, right = st.columns([1, 1])
    with left:
        st.markdown(f'<div class="result"><div class="small">Predicted character</div>'
                    f'<div class="big">{label}</div>'
                    f'<div class="small">Confidence estimate: <b>{confidence:.0%}</b></div></div>',
                    unsafe_allow_html=True)
        st.caption("Confidence is the model's own output. It is not a guarantee that the answer is correct - "
                   "a model can be confidently wrong.")
        for note in result["preprocessed"].notes:
            st.warning(note)
    with right:
        st.write("**Top predictions**")
        table = pd.DataFrame([{"Rank": i + 1, "Character": t["label"], "Probability": f"{t['probability']:.1%}"}
                              for i, t in enumerate(result["top"])])
        st.dataframe(table, use_container_width=True, hide_index=True)
        show_figure(viz.plot_top_predictions(result["top"]))


def remember(source: str, result: dict):
    """Add a prediction to this session's history."""
    st.session_state.setdefault("history", []).append(
        {"time": datetime.now().strftime("%H:%M:%S"), "source": source, "model": DATASETS[result["dataset"]]["title"],
         "prediction": result["label"], "confidence": f"{result['confidence']:.1%}"})


def show_history():
    history = st.session_state.get("history", [])
    with st.expander(f"Prediction history this session ({len(history)})"):
        if history:
            st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
        else:
            st.write("No predictions yet.")


# -------------------------------------------------------------------- pages
def page_home(dataset: str):
    hero(APP_TITLE, "A Convolutional Neural Network that reads handwritten digits and characters from images.")
    supported_banner(dataset)
    info = read_json(result_path(dataset, "dataset_info.json"))
    metrics = read_json(result_path(dataset, "metrics.json"))
    meta = load_metadata(dataset)
    if not (info and metrics and meta):
        needs_training()
        return
    if meta.get("subset_training"):
        st.warning(f"This model was trained on only {meta['subset_training']} images (quick test). "
                   "Train it fully before using its results.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Dataset", info["title"], f"{info['train_images'] + info['validation_images'] + info['test_images']:,} images")
    with c2:
        card("Classes", str(info["n_classes"]), DATASETS[dataset]["short"])
    with c3:
        card("Parameters", f"{meta['parameters']:,}", "trainable weights in the CNN")
    with c4:
        card("Test accuracy", f"{metrics['accuracy']:.2%}", f"on {metrics['test_samples']:,} unseen images")

    st.write("")
    left, right = st.columns(2)
    with left:
        st.subheader("Objective")
        st.write("Recognise a single handwritten digit or character in an image, with a CNN trained on a public dataset.")
        st.subheader("Characters this model recognises")
        chips(info["classes"])
        st.caption(DATASETS[dataset]["description"])
        st.subheader("Features")
        st.markdown("- Upload PNG / JPG / JPEG images (single or batch)\n- Draw a character with your mouse\n"
                    "- Top-3 predictions with probabilities\n- Dataset explorer and full evaluation\n"
                    "- Input validation with friendly messages\n- Download batch results as CSV")
    with right:
        st.subheader("How handwritten character recognition works")
        st.markdown("1. The picture is converted to a **28 x 28 grayscale** image: white ink on black, like the training data.\n"
                    "2. Pixel values are scaled to **0 - 1**.\n"
                    "3. **Convolution layers** find strokes, curves and loops.\n"
                    "4. **Pooling** keeps the strongest signals and shrinks the data.\n"
                    "5. **Dense layers** combine the shapes and **softmax** outputs a probability per character.\n"
                    "6. The highest probability is the prediction.")
        st.subheader("CNN architecture")
        st.markdown("Input 28x28x1 -> Conv2D(32) + ReLU -> MaxPool -> Dropout(0.25) -> Conv2D(64) + ReLU -> "
                    f"MaxPool -> Dropout(0.25) -> Flatten -> Dense(128) + ReLU -> Dropout(0.5) -> Dense({info['n_classes']}) + Softmax")


def page_upload(dataset: str):
    hero("Image Upload & Prediction", "Upload a picture with ONE handwritten character.")
    supported_banner(dataset)
    try:
        model = get_model(dataset)
    except (ModelNotFoundError, RuntimeError) as error:
        st.error(str(error))
        return

    st.caption(f"Accepted: {', '.join(e.upper() for e in ALLOWED_EXTENSIONS)} | max {MAX_UPLOAD_MB} MB | "
               "dark character on a plain light background (or the reverse) works best.")
    uploaded = st.file_uploader("Choose an image", type=ALLOWED_EXTENSIONS)
    if uploaded is not None:
        data = uploaded.getvalue()
        try:
            preprocessed = preprocess_upload(data, dataset)
        except ImageValidationError as error:
            st.error(f"This image cannot be used: {error}")
        except Exception as error:  # never crash on a strange file
            st.error(f"Unexpected problem while reading the image ({type(error).__name__}). Try another file.")
        else:
            st.image(data, caption=uploaded.name, width=260)
            show_preview = st.checkbox("Show what the CNN sees", value=True)
            if show_preview:
                from PIL import Image
                import io
                show_figure(viz.plot_preprocessing(Image.open(io.BytesIO(data)), preprocessed.image28))
            if st.button("PREDICT CHARACTER", type="primary"):
                try:
                    result = predict_preprocessed(preprocessed, dataset, model=model)
                except (ValueError, RuntimeError) as error:
                    st.error(f"The prediction could not be completed: {error}")
                else:
                    remember(uploaded.name, result)
                    prediction_card(result)

    with st.expander("Batch prediction (optional)"):
        files = st.file_uploader("Choose several images", type=ALLOWED_EXTENSIONS, accept_multiple_files=True, key="batch")
        if files and st.button("Run batch prediction"):
            rows = []
            for file in files:
                try:
                    result = predict_preprocessed(preprocess_upload(file.getvalue(), dataset), dataset, model=model)
                    rows.append({"file": file.name, "prediction": result["label"], "confidence": round(result["confidence"], 4),
                                 "second_choice": result["top"][1]["label"], "status": "ok"})
                except (ImageValidationError, ValueError) as error:
                    rows.append({"file": file.name, "prediction": "", "confidence": None, "second_choice": "", "status": str(error)})
            table = pd.DataFrame(rows)
            st.dataframe(table, use_container_width=True, hide_index=True)
            st.download_button("Download results as CSV", table.to_csv(index=False).encode("utf-8"),
                               file_name="predictions.csv", mime="text/csv")
    show_history()


def page_draw(dataset: str):
    hero("Draw Your Character", "Draw one character with the mouse and let the CNN read it.")
    supported_banner(dataset)
    if st_canvas is None:
        st.error("The drawing component is not installed.")
        st.code("pip install streamlit-drawable-canvas", language="bash")
        st.caption("If the canvas fails to load with a very new Streamlit version, run: pip install streamlit==1.38.0")
        return
    try:
        model = get_model(dataset)
    except (ModelNotFoundError, RuntimeError) as error:
        st.error(str(error))
        return

    st.session_state.setdefault("canvas_id", 0)
    left, right = st.columns([1, 1])
    with left:
        stroke = st.slider("Pen thickness", 12, 30, 20)
        st.caption("Tip: draw large, thick and centred, one character only.")
        canvas = st_canvas(fill_color="rgba(255, 255, 255, 0)", stroke_width=stroke, stroke_color="#FFFFFF",
                           background_color="#000000", height=280, width=280, drawing_mode="freedraw",
                           key=f"canvas_{st.session_state['canvas_id']}")
        b1, b2 = st.columns(2)
        clear = b1.button("Clear canvas")
        predict_clicked = b2.button("PREDICT CHARACTER", type="primary")
        if clear:
            st.session_state["canvas_id"] += 1
            st.rerun()
    with right:
        if predict_clicked:
            try:
                preprocessed = preprocess_drawing(canvas.image_data, dataset)
                result = predict_preprocessed(preprocessed, dataset, model=model)
            except ImageValidationError as error:
                st.error(str(error))
            except (ValueError, RuntimeError) as error:
                st.error(f"The prediction could not be completed: {error}")
            else:
                remember("drawing", result)
                prediction_card(result)
                st.image(preprocessed.image28, caption="28 x 28 image sent to the CNN", width=140, clamp=True)
        else:
            st.info("Draw a character, then click PREDICT CHARACTER.")
    show_history()


def page_dataset(dataset: str):
    hero("Dataset Explorer", "Look at the data the model learned from.")
    supported_banner(dataset)
    info = read_json(result_path(dataset, "dataset_info.json"))
    images, labels = read_samples(result_path(dataset, "samples.npz"))
    if info is None or images is None:
        needs_training()
        return
    classes = info["classes"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Training images", f"{info['train_images']:,}")
    with c2:
        card("Validation images", f"{info['validation_images']:,}", "part of the training data")
    with c3:
        card("Test images", f"{info['test_images']:,}", "separate official test set")
    with c4:
        card("Image size", "28 x 28 x 1", f"{info['n_classes']} classes, pixels {info['pixel_min']}-{info['pixel_max']}")
    st.write("")
    st.caption(info["description"] + f" Source: {info['source']}")

    tab_samples, tab_distribution, tab_pixels, tab_labels = st.tabs(
        ["Sample images", "Class distribution", "Pixel intensity", "Example & labels"])
    with tab_samples:
        choice = st.selectbox("Show characters", ["All"] + classes)
        shown = np.arange(len(images)) if choice == "All" else np.where(labels == classes.index(choice))[0]
        if len(shown) == 0:
            st.info("No sample of this character in the 200 saved samples.")
        else:
            shown = shown[:30]
            show_figure(viz.plot_sample_grid(images[shown], labels[shown], classes, count=len(shown), columns=6,
                                             title="Random test images with their actual labels"))
    with tab_distribution:
        show_figure(viz.plot_class_distribution(classes, info["train_class_counts"], info["test_class_counts"]))
        st.caption("Roughly balanced classes mean accuracy is a fair summary; heavy imbalance would call for per-class metrics.")
    with tab_pixels:
        show_figure(viz.plot_pixel_intensity(images))
        st.caption("Most pixels are black (0). The ink forms a small bright area in the middle.")
    with tab_labels:
        index = st.slider("Image number", 0, len(images) - 1, 0)
        show_figure(viz.plot_example_with_pixels(images[index], classes[labels[index]]))
        st.write("**Labels (class numbers used by the model):**")
        st.dataframe(pd.DataFrame({"class number": range(len(classes)), "character": classes}).T,
                     use_container_width=True)


def page_performance(dataset: str):
    hero("Model Performance", "Real results measured on the separate test set.")
    supported_banner(dataset)
    metrics = read_json(result_path(dataset, "metrics.json"))
    history = read_history(result_path(dataset, "training_history.csv"))
    meta = load_metadata(dataset)
    if metrics is None or history is None or meta is None:
        needs_training()
        return
    info = read_json(result_path(dataset, "dataset_info.json"))
    classes = info["classes"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Accuracy", f"{metrics['accuracy']:.2%}", f"{metrics['wrong_predictions']} wrong of {metrics['test_samples']:,}")
    with c2:
        card("Precision (macro)", f"{metrics['precision_macro']:.2%}")
    with c3:
        card("Recall (macro)", f"{metrics['recall_macro']:.2%}")
    with c4:
        card("F1-score (macro)", f"{metrics['f1_macro']:.2%}")
    st.caption(f"Weighted averages: precision {metrics['precision_weighted']:.2%}, recall {metrics['recall_weighted']:.2%}, "
               f"F1 {metrics['f1_weighted']:.2%}. Epochs trained: {meta['epochs_run']} (best validation loss at epoch {meta['best_epoch']}).")
    if meta.get("subset_training"):
        st.warning(f"Trained on only {meta['subset_training']} images (quick test) - not final results.")

    with st.expander("What do these metrics mean?"):
        st.markdown("- **Accuracy**: share of test images classified correctly.\n"
                    "- **Precision**: when the model says a character, how often it is right.\n"
                    "- **Recall**: of all images of a character, how many the model finds.\n"
                    "- **F1-score**: balance of precision and recall.\n"
                    "- **Macro** average: every character counts equally; **weighted**: by number of images.\n"
                    "- **Confusion matrix**: which characters get mixed up (rows = actual, columns = predicted).")

    st.subheader("Training curves")
    h = history.to_dict(orient="list")
    left, right = st.columns(2)
    with left:
        show_figure(viz.plot_accuracy(h))
    with right:
        show_figure(viz.plot_loss(h))
    gap = h["accuracy"][-1] - h["val_accuracy"][-1]
    st.caption(f"Final training accuracy {h['accuracy'][-1]:.2%} vs validation accuracy {h['val_accuracy'][-1]:.2%} "
               f"(gap {gap:+.2%}). A large positive gap would mean overfitting; both low would mean underfitting. "
               "Dropout and early stopping limit overfitting.")

    st.subheader("Confusion matrix")
    show_figure(viz.plot_confusion_matrix(metrics["confusion_matrix"], classes, f"{DATASETS[dataset]['title']} - test set"))
    if metrics["top_confusions"]:
        st.write("**Most common mistakes**")
        st.dataframe(pd.DataFrame(metrics["top_confusions"]).rename(
            columns={"true": "actual", "predicted": "predicted as", "count": "times"}), use_container_width=True, hide_index=True)
    show_figure(viz.plot_per_class_f1(metrics["per_class"]))

    st.subheader("Example predictions")
    plots = results_dir(dataset) / "plots"
    for filename in ("correct_predictions.png", "incorrect_predictions.png"):
        if (plots / filename).exists():
            st.image(str(plots / filename))

    st.subheader("Classification report")
    report = read_text(result_path(dataset, "classification_report.txt"))
    if report:
        st.code(report, language="text")

    check = metrics.get("upload_pipeline_check")
    if check and check.get("accuracy") is not None:
        st.info(f"Upload-pipeline sanity check: {check['accuracy']:.2%} correct on {check['images_checked']} test images "
                "re-drawn as dark ink on white paper and sent through the same preprocessing as uploads. "
                "A value far below the test accuracy would signal a preprocessing mismatch.")

    st.subheader("Model information and comparison")
    rows = []
    for name in available_models():
        m = read_json(result_path(name, "metrics.json"))
        md = load_metadata(name)
        if m and md:
            rows.append({"Model": DATASETS[name]["title"], "Classes": md["n_classes"], "Accuracy": round(m["accuracy"], 4),
                         "Macro F1": round(m["f1_macro"], 4), "Parameters": md["parameters"], "Epochs": md["epochs_run"],
                         "Trained": md["trained_at"]})
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("Accuracies of models with different classes are not directly comparable: more classes is a harder task.")
    summary = read_text(result_path(dataset, "model_summary.txt"))
    if summary:
        with st.expander("Keras model summary"):
            st.code(summary, language="text")


def page_about():
    hero("About Project", "Objective, method, limitations and future work.")
    st.subheader("Objective")
    st.write("Recognise handwritten digits and characters from images with a CNN, and present the system in an "
             "interactive app. CodeAlpha Machine Learning Internship - Task 3.")
    left, right = st.columns(2)
    with left:
        st.subheader("Datasets")
        st.markdown("**MNIST** - 70,000 handwritten **digits** 0-9 (60,000 train / 10,000 test), 28 x 28 grayscale.\n\n"
                    "**EMNIST** - the same format, extended to letters. Variants used here: *Balanced* (47 classes: digits, "
                    "A-Z, and 11 lowercase letters) and *Letters* (26 classes, upper and lower case merged).\n\n"
                    "**Difference:** MNIST has only digits; EMNIST adds letters (and is larger). EMNIST files are stored "
                    "transposed, which the loader corrects.")
        st.subheader("CNN explained")
        st.markdown("Convolution layers detect strokes and shapes, pooling shrinks the data, dropout fights overfitting, "
                    "dense layers decide, and softmax gives probabilities.")
        st.subheader("Technologies")
        st.write("Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Pillow, Streamlit, "
                 "streamlit-drawable-canvas")
        st.subheader("Workflow")
        st.markdown("1. Load dataset\n2. Split train / validation / test\n3. Normalise pixels\n4. Train CNN with early stopping\n"
                    "5. Evaluate on the test set\n6. Save model\n7. Predict uploaded or drawn images with identical preprocessing")
    with right:
        st.subheader("Limitations")
        st.markdown("- Unclear or unusual handwriting can fail\n- Different writing styles reduce accuracy\n"
                    "- Rotated images can reduce accuracy\n- Images with several characters are not handled: this is a "
                    "single-character classifier\n- MNIST models recognise digits only\n"
                    "- EMNIST models recognise only the classes of the chosen split (merged upper/lower case)\n"
                    "- Photos with shadows or textured paper may need cleaner images\n"
                    "- It is not a full handwriting or sentence recognition system")
        st.subheader("Future improvements")
        st.markdown("- Word and sentence recognition (CRNN with CTC)\n- Multiple languages\n- Better image preprocessing / "
                    "character segmentation\n- Larger and more diverse datasets, data augmentation\n- Model comparison and tuning")
    st.subheader("Developer")
    st.write("*Add your name here* - CodeAlpha Machine Learning Intern")


# ---------------------------------------------------------------- navigation
def main():
    st.sidebar.markdown("## ✍️ Handwriting AI")
    page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
    st.sidebar.markdown("---")

    models = available_models()
    dataset = None
    if models:
        dataset = st.sidebar.selectbox("Model", models, format_func=lambda key: DATASETS[key]["title"])
        st.sidebar.caption(DATASETS[dataset]["short"])
    else:
        st.sidebar.warning("No trained model yet")
    st.sidebar.caption("Educational demonstration")

    if page == "About Project":
        page_about()
    elif dataset is None:
        hero(APP_TITLE, "Train a model to get started.")
        needs_training()
    else:
        {"Home Dashboard": page_home, "Image Upload & Prediction": page_upload, "Draw Your Character": page_draw,
         "Dataset Explorer": page_dataset, "Model Performance": page_performance}[page](dataset)
    footer()


main()
