"""PlantLeafNet - Gradio demo.
Run:  python app.py   (after running the notebook, which creates models/plantleafnet_best.pth)
"""
import numpy as np
import torch, torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import gradio as gr
import cv2

CKPT_PATH = "models/plantleafnet_best.pth"
IMG_SIZE = 224
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(backbone, num_classes, pretrained=False):
    if backbone == "mobilenet_v2":
        m = models.mobilenet_v2(weights=None)
        in_f = m.classifier[1].in_features
    elif backbone == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        in_f = m.classifier[1].in_features
    else:
        raise ValueError(backbone)
    m.classifier = nn.Sequential(
        nn.Dropout(0.3), nn.Linear(in_f, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, num_classes)
    )
    return m


ckpt = torch.load(CKPT_PATH, map_location=device)
class_names = ckpt["class_names"]
model = build_model(ckpt["backbone"], len(class_names))
model.load_state_dict(ckpt["state_dict"])
model.to(device).eval()


def preprocess(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    x = (img / 255.0 - MEAN) / STD
    return img, torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0).to(device)


def grad_cam(x, class_idx):
    """Highlights the leaf regions the model used for its decision."""
    store = {}

    def fwd_hook(module, inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.update(grad=g))

    h = model.features[-1].register_forward_hook(fwd_hook)
    model.zero_grad()
    out = model(x)
    out[0, class_idx].backward()
    h.remove()
    w = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy()


def predict(image, threshold):
    if image is None:
        return "Please upload an image.", None, None
    img, x = preprocess(image)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0].cpu().numpy()
    top = probs.argsort()[::-1][:3]
    label_scores = {class_names[i]: float(probs[i]) for i in top}
    conf = float(probs[top[0]])
    cam = grad_cam(x, int(top[0]))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = (0.55 * img + 0.45 * heat).astype(np.uint8)
    if conf < threshold:
        msg = f"⚠️ Not confident ({conf:.0%} < {threshold:.0%}). Please upload a clearer, close-up photo of a single leaf."
    else:
        msg = f"✅ Prediction: {class_names[top[0]]} ({conf:.1%})"
    return msg, label_scores, overlay


demo = gr.Interface(
    fn=predict,
    inputs=[gr.Image(type="numpy", label="Leaf photo"),
            gr.Slider(0.1, 0.99, value=0.6, step=0.01, label="Confidence threshold")],
    outputs=[gr.Textbox(label="Result"), gr.Label(num_top_classes=3, label="Top-3 predictions"),
             gr.Image(label="Explanation (Grad-CAM: red = important area)")],
    title="🌿 PlantLeafNet – Plant Disease Detector",
    description="Upload a leaf photo to detect the plant disease. If the model is unsure, it will tell you.",
)

if __name__ == "__main__":
    demo.launch()
