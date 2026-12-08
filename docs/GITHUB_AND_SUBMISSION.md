# GitHub Upload, Screenshots and Submission Checklist

## 1. Run everything first (Windows)

```bash
python -m venv venv                  # private Python environment
venv\Scripts\activate                # PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt      # install libraries (TensorFlow is large)
python train_model.py                # Stage 1: train on MNIST digits (downloads MNIST)
streamlit run app.py                 # open the app
```

Optional Stage 2 (letters):

```bash
python dataset_loader.py --download emnist_balanced     # about 560 MB
python train_model.py --dataset emnist_balanced
```

Tip: `python train_model.py --max-train 5000 --epochs 3` is a quick code check; retrain without those flags for your real results. If `pip install tensorflow` fails, use Python 3.10, 3.11 or 3.12. If the drawing canvas errors, run `pip install streamlit==1.38.0`.

## 2. Upload to GitHub

1. On github.com click **New repository**, name it `CodeAlpha_HandwrittenCharacterRecognition`, make it Public, do NOT tick "Add a README", then **Create repository**.
2. Copy the repository URL it shows.
3. In the project folder:

```bash
git init
git add .
git commit -m "Complete Handwritten Character Recognition Project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/CodeAlpha_HandwrittenCharacterRecognition.git
git push -u origin main
```

Replace the whole URL after `origin` with the one from step 2.

`.gitignore` keeps out `venv/`, caches, and large dataset files (`data/emnist/`). The trained models in `models/` and results in `results/` are small and ARE uploaded, so reviewers can open the app straight away. Keep them from the same training run as the numbers in your README.

## 3. Screenshots

Save in `screenshots/` with these names:

| File | What to capture |
|---|---|
| `01_home_dashboard.png` | Home page with the cards |
| `02_dataset_sample_images.png` | Sample images grid (Dataset Explorer) |
| `03_dataset_explorer.png` | Class distribution tab |
| `04_cnn_training_graphs.png` | Accuracy and loss curves |
| `05_confusion_matrix.png` | Confusion matrix |
| `06_image_upload_page.png` | Upload page with an image and "what the CNN sees" |
| `07_prediction_result.png` | Result card with top 3 |
| `08_drawing_canvas.png` | Canvas with a drawing and prediction |
| `09_model_performance_dashboard.png` | Whole Model Performance page |

Add one to the README with `![Description](screenshots/01_home_dashboard.png)`, then `git add .`, `git commit -m "Add screenshots"`, `git push`.

## 4. Final submission checklist

- [ ] `python train_model.py` finished and printed your real test accuracy
- [ ] `streamlit run app.py` works; all six pages open
- [ ] Upload and drawing predictions work; an empty, corrupted or wrong-type file shows a friendly message
- [ ] README results table filled from `results/<dataset>/metrics.json`
- [ ] Name added in README and on the About page in `app.py`
- [ ] Screenshots added
- [ ] Repository public and named `CodeAlpha_HandwrittenCharacterRecognition`; no `venv/` or dataset pushed
- [ ] Video recorded with your real numbers (`docs/VIDEO_SCRIPT.md`)
- [ ] LinkedIn post with video, GitHub link and CodeAlpha tag
- [ ] You can explain: convolution, pooling, dropout, softmax, validation vs test data, overfitting, why MNIST cannot recognise letters, and why preprocessing must match training
