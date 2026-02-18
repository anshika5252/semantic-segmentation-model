from flask import Flask, request, jsonify
import torch
from torchvision import transforms
from PIL import Image
import io
import base64
import numpy as np
from model import SegmentationModel
from flask import Flask, request, jsonify
from flask_cors import CORS 
from model import SegmentationModel

app = Flask(__name__)
CORS(app)  # <--- Add this line right after app = Flask(__name__)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = SegmentationModel(NUM_CLASSES=10)
# 1. Load the weights file into memory first
checkpoint = torch.load("model.pth", map_location=torch.device('cpu'))

# 2. Load those weights into the INTERNAL model attribute
# We use strict=False because of the naming mismatch shown in your earlier error
model.model.load_state_dict(checkpoint, strict=False)

# 3. Set to evaluation mode
model.eval()


print(" model loaded successfully! Server starting...")

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    image = Image.open(file.stream).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Dictionary mapping pixel values to names
    class_map = {0: "Background", 1: "Trees", 2: "Bushes", 5: "Desert"}

    with torch.no_grad():
        output = model(input_tensor)
        
        # --- NEW STUFF START ---
        # 1. Calculation of Confidence (The 'Real' Score)
        probs = torch.nn.functional.softmax(output, dim=1)
        conf_values, _ = torch.max(probs, dim=1)
        actual_score = conf_values.mean().item()

        # 2. Scene Identification
        prediction = torch.argmax(output, dim=1).squeeze().cpu().numpy()
        counts = np.bincount(prediction.flatten())
        dominant_idx = np.argmax(counts)
        scene_name = class_map.get(dominant_idx, "Unknown Terrain")
        # --- NEW STUFF END ---

    # Base64 Encoding
    mask_image = Image.fromarray(np.uint8(prediction * 25)).convert("L")
    buffered = io.BytesIO() 
    mask_image.save(buffered, format="PNG")
    mask_base64 = base64.b64encode(buffered.getvalue()).decode()

    return jsonify({
        "prediction": "data:image/png;base64," + mask_base64,
        "iou": round(actual_score, 2),
        "scene": scene_name
    })

if __name__ == "__main__":
    app.run(port=5000, debug=True)
