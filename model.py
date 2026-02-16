import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

model = models.efficientnet_b0(weights="DEFAULT")
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def predict_image(image):
    img = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(img)

    confidence = torch.softmax(output, dim=1).max().item()

    label = "Fake" if confidence > 0.5 else "Real"

    return label, confidence
