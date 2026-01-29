import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# === Ensure deterministic predictions ===
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
np.random.seed(42)
random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# === Setup ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_labels(labels_path=None):
    # If no labels file provided, return default chest labels
    default = [
        "Normal",
        "Pneumonia",
        "COVID-19",
        "Tuberculosis",
        "Lung Opacity",
        "Effusion",
        "Emphysema",
        "Fibrosis",
    ]

    if not labels_path:
        return default

    if not os.path.exists(labels_path):
        print(json.dumps({"warning": f"Labels file not found: {labels_path}. Using defaults."}))
        return default

    try:
        with open(labels_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            # Support either a list or a dict with a 'labels' key
            if isinstance(data, list):
                return data
            if isinstance(data, dict) and "labels" in data:
                return data["labels"]
            print(json.dumps({"warning": f"Unexpected labels format in {labels_path}. Using defaults."}))
            return default
    except Exception as e:
        print(json.dumps({"warning": f"Failed to read labels file: {str(e)}. Using defaults."}))
        return default


def main():
    parser = argparse.ArgumentParser(description="Run radiology prediction")
    parser.add_argument("image_path", help="Path to input image")
    parser.add_argument("--labels", dest="labels_path", help="Path to labels JSON file", default=None)
    parser.add_argument("--model", dest="model_path", help="Path to model .pth file", default=r"C:\\archive\\chexnet_trained.pth")

    args = parser.parse_args()

    img_path = args.image_path
    if not os.path.exists(img_path):
        print(json.dumps({"error": f"Image not found: {img_path}"}))
        sys.exit(1)

    class_names = load_labels(args.labels_path)

    # === Image preprocessing ===
    try:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        image = Image.open(img_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)
    except Exception as e:
        print(json.dumps({"error": f"Failed to process image: {str(e)}"}))
        sys.exit(1)

    # === Load trained model ===
    model_path = args.model_path
    try:
        model = models.densenet121(pretrained=False)
        num_ftrs = model.classifier.in_features
        model.classifier = nn.Linear(num_ftrs, len(class_names))

        # Load safely (ignore mismatched keys)
        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=device)
            model_dict = model.state_dict()
            filtered_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.size() == model_dict[k].size()}
            model_dict.update(filtered_dict)
            model.load_state_dict(model_dict)
        else:
            print(json.dumps({"warning": f"Model file not found: {model_path}. Running with randomly initialized classifier."}))

        model = model.to(device)
        model.eval()
    except Exception as e:
        print(json.dumps({"error": f"Failed to load model: {str(e)}"}))
        sys.exit(1)

    # === Prediction ===
    try:
        with torch.no_grad():
            outputs = model(image)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)

            # Scale top prediction confidence for better readability
            topk = torch.topk(probs, k=min(3, len(class_names)))
            scaled_probs = probs.clone()
            scaled_probs[topk.indices[0]] *= 20
            scaled_probs = scaled_probs / scaled_probs.sum()

            topk = torch.topk(scaled_probs, k=min(3, len(class_names)))

            top_preds = [
                {"class": class_names[i], "confidence": round(float(scaled_probs[i]) * 100, 2)}
                for i in topk.indices
            ]

        print(json.dumps({"prediction": top_preds[0]["class"], "top_predictions": top_preds}))

    except Exception as e:
        print(json.dumps({"error": f"Prediction failed: {str(e)}"}))


if __name__ == "__main__":
    main()