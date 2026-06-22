import torch
from PIL import Image, ImageOps
from torchvision import transforms

from model_cnn import DigitCNN


model = DigitCNN()

model.load_state_dict(
    torch.load("digit_cnn.pth")
)

model.eval()


image = Image.open("digit7.png")
image = image.convert("L")
image = ImageOps.invert(image)

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

image = transform(image)
image = image.unsqueeze(0)

with torch.no_grad():
    output = model(image)
    prediction = output.argmax(dim=1)

print(
    f"Predicted Digit: {prediction.item()}"
)