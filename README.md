# Bone Fracture Identification in X-ray Images using Deep CNNs

Identification of bone fractures in X-ray images with deep convolutional neural networks. The project covers the full workflow: image preprocessing and augmentation, transfer learning with DenseNet121 and ResNet50, a custom CNN baseline, model evaluation, Grad-CAM visualisation of the regions behind each prediction, and a Flask interface for running inference on a single X-ray.

## How it works

X-ray images are loaded from a folder dataset (`fractured` / `normal`), resized, contrast-enhanced with CLAHE and normalised. Three models are trained and compared on the same split: a custom CNN built from scratch, DenseNet121 and ResNet50 with ImageNet weights and fine-tuned top layers. The best model is saved and served through the Flask app, which returns the predicted class, confidence and a Grad-CAM heatmap overlay.

## Project structure

- `bonefracture/` — package split into config, preprocessing, model, training, evaluation, prediction and Grad-CAM modules
- `notebooks/bone_fracture_training.ipynb` — end-to-end training and evaluation notebook
- `app.py` — Flask interface for single-image prediction
- `tests/` — tests for preprocessing and model construction

## Tech used

Python, TensorFlow / Keras, OpenCV, NumPy, Pandas, scikit-learn, Matplotlib, Flask

## How to run

```bash
pip install -r requirements.txt
python -m bonefracture.train --data data/ --epochs 30
python app.py
```

Place the dataset under `data/train` and `data/val`, each with `fractured` and `normal` subfolders. Training writes the best checkpoint to `models/best_model.h5`, which the Flask app loads when present.
