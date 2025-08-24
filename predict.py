# predict.py
import sys, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms

# --- та же модель, что в train_mnist.py ---
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.pool  = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 64, 3)
        self.pool2 = nn.MaxPool2d(2)
        self.fc1   = nn.Linear(64*5*5, 128)
        self.fc2   = nn.Linear(128, 10)
    def forward(self, x):
        x = F.relu(self.conv1(x))             # 28->26
        x = self.pool(F.relu(self.conv2(x)))  # 26->12
        x = self.pool2(F.relu(self.conv3(x))) # 12->5
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=0.2, training=self.training)
        return self.fc2(x)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# --- подготовка картинки ---
def load_and_preprocess(path: str):
    img = Image.open(path).convert("L")  # серое
    # авто-инверсия для «чёрная цифра на белом фоне» → как в MNIST (белая на чёрном)
    if ImageStat := getattr(Image, "Stat", None):  # на случай старых PIL
        pass
    # простая эвристика без ImageStat:
    mean = sum(img.getdata()) / (img.size[0]*img.size[1]) / 255.0
    if mean > 0.5:
        img = ImageOps.invert(img)

    # вписать в 28x28 с сохранением пропорций и паддингом
    desired = 28
    w, h = img.size
    scale = (desired-4) / max(w, h)  # небольшое поле по краям
    new_w, new_h = max(1, int(w*scale)), max(1, int(h*scale))
    img = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("L", (desired, desired), color=0)
    left = (desired - new_w) // 2
    top  = (desired - new_h) // 2
    canvas.paste(img, (left, top))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    x = transform(canvas).unsqueeze(0)  # 1x1x28x28
    return x, canvas

def main(path: str):
    # загрузка весов
    model = Net().to(device)
    state = torch.load("mnist_cnn.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()

    x, vis = load_and_preprocess(path)
    x = x.to(device)

    with torch.no_grad():
        logits = model(x)
        probs = logits.softmax(dim=1).squeeze(0).cpu()
        pred = int(probs.argmax().item())

    print(f"Predicted: {pred}")
    # топ-3 для наглядности
    top3 = torch.topk(probs, 3)
    print("Top-3:", [(int(i), float(p)) for p, i in zip(top3.values, top3.indices)])

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py path/to/image.png")
        sys.exit(1)
    main(sys.argv[1])
