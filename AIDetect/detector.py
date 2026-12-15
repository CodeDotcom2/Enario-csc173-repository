
import io, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CLASS_NAMES = {0: "FAKE (AI)", 1: "REAL (HUMAN)"}          # fake = 0, real = 1
norm = transforms.Compose([transforms.ToTensor(),
                           transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def to_model_input(img):
    img = img.convert("RGB").resize((224, 224))             # same as the training images
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=90); buf.seek(0)
    return norm(Image.open(buf).convert("RGB"))

def load_detector(weights_path, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), device

@torch.no_grad()
def predict(model, img, device):
    p_fake = torch.softmax(model(to_model_input(img).unsqueeze(0).to(device)), dim=1)[0, 0].item()
    return (CLASS_NAMES[0] if p_fake >= 0.5 else CLASS_NAMES[1]), p_fake
