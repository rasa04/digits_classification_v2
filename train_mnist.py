# train_mnist.py
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 1) Девайс: MPS на М1 (или CPU, если что-то пойдёт не так)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", device)

# === Dataset normalization stats ===
# Для MNIST принято нормализовать пиксели (после ToTensor → диапазон 0..1)
# по формуле: x_hat = (x - mean) / std.
# Эти значения — эмпирические статистики ОБУЧАЮЩЕЙ выборки MNIST:
#   mean = 0.1307, std = 0.3081  (один канал → кортеж из одного числа).
# Зачем: «центрируем» входы к ~0 и приводим разброс к ~1 → стабильнее и быстрее обучение.
# Важно: те же значения должны использоваться и на инференсе (см. predict.py),
# иначе распределения train/test разойдутся.
#
# Если используете СВОЙ датасет — пересчитайте mean/std для своих данных
# (после ToTensor) и подставьте сюда. Для RGB понадобятся три числа на канал.
MNIST_MEAN = (0.1307,)
MNIST_STD  = (0.3081,)


# === Input transforms ===
# Мы описываем ПРЕОБРАЗОВАНИЯ, которые применяются к каждому изображению перед подачей в сеть.
# Важно: порядок имеет значение — сначала переводим в тензор (и масштабируем в 0..1),
# затем нормализуем по заранее известным статистикам датасета (mean/std).
#
# 1) transforms.ToTensor()
#    - Конвертирует PIL.Image (или numpy array) -> torch.Tensor с типом float32.
#    - Меняет порядок каналов с HxWxC -> CxHxW.
#    - Масштабирует пиксели из [0..255] -> [0..1] делением на 255.0.
#      Пример: 0  -> 0.0;  127 -> ~0.498;  255 -> 1.0.
#
# 2) transforms.Normalize(MNIST_MEAN, MNIST_STD)
#    - Применяет поКАНАЛЬНУЮ нормализацию: x_hat = (x - mean) / std.
#    - Для MNIST один канал (grayscale), поэтому используем кортеж из ОДНОГО числа:
#        MNIST_MEAN = (0.1307,), MNIST_STD = (0.3081,)
#      Эти значения — среднее и стандартное отклонение всего train-набора MNIST (после ToTensor).
#    - Зачем: центрируем входы (среднее ~0) и приводим разброс к ~1 → устойчивее/быстрее обучение.
#    - ВАЖНО: те же mean/std должны использоваться и при ИНФЕРЕНСЕ (в predict.py),
#      иначе распределения train/test «разъедутся», и метрика просядет.
#
# Мини-пример в уме:
#   Пусть пиксель после ToTensor = 0.5.
#   Тогда x_hat = (0.5 - 0.1307) / 0.3081 ≈ 1.20  (т.е. «на 1.2 σ светлее среднего»).
#
# Частые ошибки:
#   - Перепутать порядок: Normalize ДОЛЖЕН идти ПОСЛЕ ToTensor().
#   - Забыть синхронизировать mean/std между train и predict.
#   - Для RGB-датасетов нужны ТРИ числа на канал, например (mR,mG,mB) и (sR,sG,sB).
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MNIST_MEAN, MNIST_STD),
])

train_ds = datasets.MNIST(root="./data", train=True,  download=False, transform=transform)
test_ds  = datasets.MNIST(root="./data", train=False, download=False, transform=transform)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True,  num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False, num_workers=0)

# 3) Модель: простая CNN (уровня LeNet)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)     # 28->26
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)    # 26->24
        self.pool  = nn.MaxPool2d(2)                     # 24->12
        # после conv2+pool размер карты признаков: 64 x 12 x 12 -> ещё один pool:
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3)    # 12->10
        self.pool2 = nn.MaxPool2d(2)                     # 10->5
        self.fc1   = nn.Linear(64*5*5, 128)
        self.fc2   = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))        # 1x28x28 -> 32x26x26
        x = self.pool(F.relu(self.conv2(x)))  # -> 64x12x12
        x = self.pool2(F.relu(self.conv3(x))) # -> 64x5x5
        x = x.view(x.size(0), -1)        # -> 64*5*5
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.fc2(x)
        return x

model = Net().to(device)
opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
lossf = nn.CrossEntropyLoss()

# 4) Тренировка (2 эпохи — быстро увидеть результат)
def train_epoch(epoch):
    model.train()
    total, correct, running_loss = 0, 0, 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        logits = model(x)
        loss = lossf(logits, y)
        loss.backward()
        opt.step()
        running_loss += loss.item() * x.size(0)
        pred = logits.argmax(1)
        total += y.size(0)
        correct += (pred == y).sum().item()
    print(f"Epoch {epoch}: loss={running_loss/total:.4f}, train_acc={correct/total:.4f}")

def evaluate():
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(1)
            total += y.size(0)
            correct += (pred == y).sum().item()
    acc = correct/total
    print(f"Test accuracy: {acc:.4f}")
    return acc

for ep in range(0, 10):  # 10 эпох
    train_epoch(ep)
    evaluate()

# 5) Сохранить веса
torch.save(model.state_dictw(), "mnist_cnn.pt")
print("Saved to mnist_cnn.pt")
