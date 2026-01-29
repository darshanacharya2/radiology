import argparse
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import os

# Define the specific model
MODEL_NAME = "prithivMLmods/Bone-Fracture-Detection"

def predict_fracture(image_path):
    print(f"🔄 Processing image: {image_path}...")
    
    try:
        # 1. Load Image
        if not os.path.exists(image_path):
            print(f"❌ Error: File not found at {image_path}")
            return

        image = Image.open(image_path).convert("RGB")
        
        # 2. Load Model & Processor
        # (Cached automatically by Hugging Face after first run)
        processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
        model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)

        # 3. Preprocess
        inputs = processor(images=image, return_tensors="pt")

        # 4. Inference
        with torch.no_grad():
            outputs = model(**inputs)
        
        # 5. Process Results
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        
        # Get the predicted class index
        predicted_class_idx = logits.argmax(-1).item()
        
        # Get label and confidence
        predicted_label = model.config.id2label[predicted_class_idx]
        confidence = probabilities[0][predicted_class_idx].item() * 100

        # 6. Display Output
        print("-" * 30)
        print("🦴 FRACTURE DETECTION REPORT")
        print("-" * 30)
        print(f"Prediction: {predicted_label}")
        print(f"Confidence: {confidence:.2f}%")
        
        if predicted_label == "Fractured":
            print("\n⚠️  CONCLUSION: Fracture detected. Medical attention recommended.")
        else:
            print("\n✅ CONCLUSION: No fracture detected.")
        print("-" * 30)

    except Exception as e:
        print(f"❌ An error occurred: {e}")

if __name__ == "__main__":
    # Setup command line argument parsing
    parser = argparse.ArgumentParser(description="Detect bone fractures in X-ray images.")
    parser.add_argument("image", type=str, help="Path to the X-ray image file")
    
    args = parser.parse_args()
    
    predict_fracture(args.image)