# 🌿 PlantLeafNet – Plant Disease Detection (Transfer Learning)

Classifies leaf photos from the PlantVillage dataset (38 classes) using pre-trained MobileNetV2 and EfficientNet-B0.

## Project structure
```
PlantLeafNet/
├── PlantLeafNet.ipynb   # main notebook (EDA → training → evaluation → optimization)
├── app.py               # Gradio web demo (threshold + Grad-CAM explanation)
├── requirements.txt
├── models/              # created by the notebook (best model, ONNX, class names)
└── outputs/
```

## How to run
1. `pip install -r requirements.txt`
2. Open `PlantLeafNet.ipynb` (Jupyter or Google Colab with a GPU) and run all cells top to bottom.
   The dataset is downloaded automatically with `kagglehub`
   (or set `DATA_DIR` in the config cell to a manually downloaded folder).
3. Run the demo: `python app.py`

## What's inside
- EDA, quality checks, stratified 70/15/15 split
- Albumentations augmentation + PyTorch DataLoader pipeline
- Two backbones, custom head (Dropout), label smoothing, staged training with differential learning rates
- Ablation study, metrics (accuracy, macro/micro F1, per-class), confusion matrix, Grad-CAM error analysis
- Baseline CNN comparison, dynamic INT8 quantization, ONNX export, speed/size benchmark
- Insights and deployment recommendations

## Results
Fill in after running the notebook (see the comparison table in section 4.3).

| Model | Test accuracy | Macro F1 | Size (MB) | CPU ms/img |
|---|---|---|---|---|
| Baseline CNN | | | | |
| MobileNetV2 | | | | |
| EfficientNet-B0 | | | | |
