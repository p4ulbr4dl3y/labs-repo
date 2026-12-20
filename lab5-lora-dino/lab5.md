## Ячейка 1

# Лабораторная работа № 5

## Дообучение DINOv2 методом LoRA для классификации TinyImageNet-200

**Цель:** не обучать предобученную сеть DINOv2, обучать только низкоранговые адаптеры LoRA в слоях внимания и новую классификационную голову. Сравнить результат с линейным классификатором на замороженных признаках сети при одинаковом входе и одинаковой предобработке.

**Условия запуска:**

- Устройство: Apple M2, PyTorch на MPS, без CUDA.
- Вход модели: 112×112. Исходные картинки TinyImageNet имеют размер 64×64. Вход 224 не добавляет информации, но увеличивает число векторов после разбиения на патчи с 65 до 257 и цену эпохи примерно вчетверо. Размер 112 кратен стороне патча 14 и даёт сетку 8×8.
- Сеть DINOv2 ViT-S/14: веса не обновляются.
- Обучаются: адаптеры LoRA ранга 8 в проекциях qkv всех 12 блоков и линейная голова на 200 классов.
- Обучение LoRA: 3 эпохи, после каждой эпохи измеряется точность на валидации.

## Ячейка 2

```python
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision.transforms as T

ROOT = Path.home() / "lab5-local"
DATA_ROOT = ROOT / "data" / "tiny-imagenet-200"
RES_ROOT = ROOT / "resources"
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tiny_imagenet.tiny_imagenet_dataset import CsvDataset, get_valid_transform
from tiny_imagenet.tiny_imagenet_evaluate import ImageNetEvaluate

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
IMG_SIZE = 112
NUM_CLASSES = 200
BATCH = 32
EPOCHS = 3
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

print("Python:", sys.version.split()[0], "| ОС:", platform.platform())
print("PyTorch:", torch.__version__, "| устройство:", DEVICE)
print("Данные:", DATA_ROOT, "| существуют:", DATA_ROOT.exists())
assert DATA_ROOT.exists(), "Нет папки с TinyImageNet, см. tinyimagenet.sh"
```

```text
Python: 3.12.13 | ОС: macOS-27.3-arm64-arm-64bit
PyTorch: 2.15.0 | устройство: mps
Данные: /Users/yegor/lab5-local/data/tiny-imagenet-200 | существуют: True
```


## Ячейка 3

## 1. Данные

TinyImageNet-200: 100 000 изображений для обучения, 10 000 для валидации, 200 классов, исходный размер 64×64. Метки заданы готовыми файлами CSV (`filepath,label`), номера классов от 0 до 199. Используется класс `CsvDataset` из комплекта задания, внутренний буфер картинок отключён (`use_cash=False`), чтобы картинки не копировались в память между процессами загрузки данных.

Преобразования изображений:

- обучение: случайная обрезка с изменением масштаба до 112 (`RandomResizedCrop(112, scale=(0.5, 1.0))`), случайное отражение по горизонтали, нормализация средними и стандартными отклонениями ImageNet в порядке RGB (статистики DINOv2);
- валидация и получение признаков: преобразование `get_valid_transform` из комплекта (увеличение до 128, обрезка по центру до 112) с теми же статистиками.

## Ячейка 4

```python
DINO_MEAN = [0.485, 0.456, 0.406]
DINO_STD = [0.229, 0.224, 0.225]

train_transform = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(DINO_MEAN, DINO_STD),
])
val_transform = get_valid_transform(IMG_SIZE, DINO_MEAN, DINO_STD)

train_ds = CsvDataset(str(RES_ROOT / "train.csv"), str(DATA_ROOT),
                      transform=train_transform, use_cash=False)
val_ds = CsvDataset(str(RES_ROOT / "validation.csv"), str(DATA_ROOT),
                    transform=val_transform, use_cash=False)
print("Обучение:", len(train_ds), "| валидация:", len(val_ds))
print("Метки обучения от", int(train_ds.df["label"].min()), "до", int(train_ds.df["label"].max()),
      "| классов:", int(train_ds.df["label"].nunique()))

probe_x, probe_y = val_ds[0]
print("Пример валидации после трансформаций:", tuple(probe_x.shape), probe_x.dtype, "| метка:", int(probe_y))
```

```text
Обучение: 100000 | валидация: 10000
Метки обучения от 0 до 199 | классов: 200
Пример валидации после трансформаций: (3, 112, 112) torch.float32 | метка: 23
```


## Ячейка 5

## 2. Модель и LoRA

Сеть берётся из официального кода DINOv2 (`dinov2_vits14`): структура ViT-S, сторона патча 14×14, размерность вектора после патча 384, 12 блоков трансформера. На входе 112×112 получается сетка патчей 8×8. Позиционные векторы подрезаются или растягиваются до нужной сетки внутри самой реализации DINOv2, отдельно ничего делать не требуется.

В LoRA вес линейной проекции $W$ остаётся без изменений. Рядом обучается приращение низкого ранга $\Delta W = BA$, где $A \in \mathbb{R}^{r \times d}$, $B \in \mathbb{R}^{d_{out} \times r}$, $r \ll d$, а выход равен

$$y = Wx + \frac{\alpha}{r} B A x$$

Матрица $B$ сначала равна нулю, поэтому сразу после добавления адаптера модель работает точно как исходная. Обновляются только матрицы $A$, $B$ и классификационная голова на векторе CLS.

В DINOv2 проекции Q, K, V объединены в одну матрицу `qkv` размером 384→1152. Адаптер поэтому ставится на всю матрицу `qkv`, включая проекцию K, а не только на Q и V, как в исходном описании LoRA. Влияние этого упрощения отдельно не измерялось.

## Ячейка 6

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.lora_A.T @ self.lora_B.T)


class DinoClassifier(nn.Module):
    def __init__(self, backbone, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, num_classes)

    def forward(self, x):
        feats = self.backbone(x)          # нормализованный CLS-токен, (B, 384)
        return self.head(feats)


backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True)
n_total = sum(p.numel() for p in backbone.parameters())
print("Параметров бэкбона:", n_total)
print("embed_dim:", backbone.embed_dim, "| блоков:", len(backbone.blocks),
      "| первый блок, проекция qkv:", backbone.blocks[0].attn.qkv)
```

```text
Using cache found in /Users/yegor/.cache/torch/hub/facebookresearch_dinov2_main
/Users/yegor/.cache/torch/hub/facebookresearch_dinov2_main/dinov2/layers/swiglu_ffn.py:51: UserWarning: xFormers is not available (SwiGLU)
  warnings.warn("xFormers is not available (SwiGLU)")
/Users/yegor/.cache/torch/hub/facebookresearch_dinov2_main/dinov2/layers/attention.py:33: UserWarning: xFormers is not available (Attention)
  warnings.warn("xFormers is not available (Attention)")
/Users/yegor/.cache/torch/hub/facebookresearch_dinov2_main/dinov2/layers/block.py:40: UserWarning: xFormers is not available (Block)
  warnings.warn("xFormers is not available (Block)")
```

```text
Параметров бэкбона: 22056576
embed_dim: 384 | блоков: 12 | первый блок, проекция qkv: Linear(in_features=384, out_features=1152, bias=True)
```


## Ячейка 7

```python
# Проверка формы выхода и контроль нуля: до внедрения LoRA и после, с B = 0,
# модель обязана выдавать одинаковые признаки (адаптер стартует с тождества).
backbone = backbone.to(DEVICE).eval()
test_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
with torch.no_grad():
    xb, _ = next(iter(test_loader))
    feats_before = backbone(xb.to(DEVICE)).cpu()
print("Признаки CLS:", tuple(feats_before.shape))

for blk in backbone.blocks:
    blk.attn.qkv = LoRALinear(blk.attn.qkv, r=8, alpha=16.0)
for n, p in backbone.named_parameters():
    p.requires_grad_("lora_" in n)
with torch.no_grad():
    feats_after = backbone(xb.to(DEVICE)).cpu()
print("max |до LoRA - после внедрения с B=0| =", float((feats_before - feats_after).abs().max()))
assert torch.allclose(feats_before, feats_after, atol=1e-5), "LoRA старт не тождественен модели"
print("Старт адаптера корректен: модель не изменилась")
```

```text
Признаки CLS: (8, 384)
```

```text
max |до LoRA - после внедрения с B=0| = 0.0
Старт адаптера корректен: модель не изменилась
```


## Ячейка 8

## 3. Базовый вариант: линейный классификатор на замороженных признаках

До обучения адаптера измеряется, что даёт линейный классификатор поверх замороженных признаков DINOv2. Признаки извлекаются один раз для обучения и валидации без случайных преобразований, только с валидационной обработкой, и сохраняются на диск. На сохранённых признаках обучается одна линейная голова. Этот вариант служит нижней границей сравнения: если LoRA не лучше него, адаптация не нужна.

## Ячейка 9

```python
def extract_features(ds, batch_size=64):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    all_feats, all_labels = [], []
    backbone.eval()
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            all_feats.append(backbone(x.to(DEVICE)).cpu())
            all_labels.append(y)
            if i % 200 == 0:
                print(f"  пакет {i}/{len(loader)}")
    return torch.cat(all_feats), torch.cat(all_labels)


t0 = time.time()
train_feats_path = ART / "train_feats.pt"
val_feats_path = ART / "val_feats.pt"
if train_feats_path.exists() and val_feats_path.exists():
    train_feats = torch.load(train_feats_path)
    val_feats = torch.load(val_feats_path)
    print("Кэш признаков найден, извлечение пропущено")
else:
    print("Извлечение признаков обучения...")
    tr_feats, tr_labels = extract_features(train_ds)
    print("Извлечение признаков валидации...")
    va_feats, va_labels = extract_features(val_ds)
    train_feats = {"feats": tr_feats, "labels": tr_labels}
    val_feats = {"feats": va_feats, "labels": va_labels}
    torch.save(train_feats, train_feats_path)
    torch.save(val_feats, val_feats_path)
print("Время извлечения/загрузки, с:", round(time.time() - t0, 1))
print("Признаки обучения:", tuple(train_feats["feats"].shape),
      "| валидации:", tuple(val_feats["feats"].shape))
```

```text
Кэш признаков найден, извлечение пропущено
Время извлечения/загрузки, с: 0.0
Признаки обучения: (100000, 384) | валидации: (10000, 384)
```


## Ячейка 10

```python
# Линейный пробник: обучаем только голову на замороженных признаках.
torch.manual_seed(SEED)
probe = nn.Linear(train_feats["feats"].shape[1], NUM_CLASSES).to(DEVICE)
opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-4)
Xtr, ytr = train_feats["feats"].to(DEVICE), train_feats["labels"].to(DEVICE)
Xva, yva = val_feats["feats"].to(DEVICE), val_feats["labels"].to(DEVICE)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15 * math.ceil(len(Xtr) / 1024))
crit = nn.CrossEntropyLoss(label_smoothing=0.1)
for epoch in range(15):
    probe.train()
    perm = torch.randperm(len(Xtr), device=DEVICE)
    for i in range(0, len(Xtr), 1024):
        idx = perm[i:i + 1024]
        opt.zero_grad()
        loss = crit(probe(Xtr[idx]), ytr[idx])
        loss.backward(); opt.step(); sched.step()
probe.eval()
with torch.no_grad():
    probe_train_acc = float((probe(Xtr).argmax(1) == ytr).float().mean())
    probe_val_acc = float((probe(Xva).argmax(1) == yva).float().mean())
print(f"Линейный пробник: accuracy на обучении {probe_train_acc:.4f} | на валидации {probe_val_acc:.4f}")
del Xtr, ytr, Xva, yva
torch.mps.empty_cache()
```

```text
Линейный пробник: accuracy на обучении 0.7350 | на валидации 0.6522
```


## Ячейка 11

## 4. Обучение LoRA

Настройки зафиксированы до запуска:

| Параметр | Значение |
|---|---|
| Ранг LoRA / alpha | 8 / 16 (масштаб 2.0) |
| Куда ставится адаптер | qkv во всех 12 блоках |
| Голова | Linear 384→200 от вектора CLS |
| Оптимизатор | AdamW, скорость обучения адаптера 1e-3, головы 3e-3, decay весов 0.05 |
| Расписание скорости обучения | косинусное по всем шагам трёх эпох |
| Функция потерь | CrossEntropy со сглаживанием меток 0.1 |
| Размер пакета / вход | 32 / 112×112 |
| Устройство | MPS, без пониженной точности (FP32) |

## Ячейка 12

```python
net = DinoClassifier(backbone, NUM_CLASSES).to(DEVICE)
lora_params = [p for n, p in net.named_parameters() if "lora_" in n and p.requires_grad]
head_params = list(net.head.parameters())
n_lora = sum(p.numel() for p in lora_params)
n_head = sum(p.numel() for p in head_params)
n_all = sum(p.numel() for p in net.parameters())
print(f"LoRA параметров: {n_lora} | голова: {n_head} | обучается всего: {n_lora + n_head} из {n_all} ({100 * (n_lora + n_head) / n_all:.2f}%)")

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
optimizer = torch.optim.AdamW([
    {"params": lora_params, "lr": 1e-3},
    {"params": head_params, "lr": 3e-3},
], weight_decay=0.05)
total_steps = EPOCHS * len(train_loader)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
history = []
print("Шагов на эпоху:", len(train_loader), "| всего шагов:", total_steps)


def train_one_epoch(epoch: int):
    net.train()
    t0 = time.time()
    running_loss, correct, seen = 0.0, 0, 0
    for step, (x, y) in enumerate(train_loader):
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = net(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        scheduler.step()
        running_loss += float(loss) * len(y)
        correct += int((logits.argmax(1) == y).sum())
        seen += len(y)
        if step % 500 == 0:
            print(f"эпоха {epoch} шаг {step}/{len(train_loader)} loss {running_loss / seen:.4f} "
                  f"acc {correct / seen:.4f} прошло {time.time() - t0:.0f} с")
    return running_loss / seen, correct / seen, time.time() - t0


def save_checkpoint(epoch: int):
    state = {"epoch": epoch,
             "lora": {n: p.detach().cpu() for n, p in backbone.named_parameters() if "lora_" in n},
             "head": {n: p.detach().cpu() for n, p in net.head.named_parameters()}}
    torch.save(state, ART / f"lora_epoch{epoch}.pt")
```

```text
LoRA параметров: 147456 | голова: 77000 | обучается всего: 224456 из 22281032 (1.01%)
Шагов на эпоху: 3125 | всего шагов: 9375
```


## Ячейка 13

```python
epoch = 1
avg_loss, train_acc, secs = train_one_epoch(epoch)
print(f"Эпоха {epoch}: loss {avg_loss:.4f} | train acc {train_acc:.4f} | {secs:.0f} с")
val_acc = ImageNetEvaluate(val_loader, net, DEVICE).evaluate()
print(f"Эпоха {epoch}: val top-1 = {val_acc:.4f}")
history.append({"epoch": epoch, "loss": avg_loss, "train_acc": train_acc,
                "val_acc": val_acc, "seconds": secs})
save_checkpoint(epoch)
```

```text
/var/folders/lg/x662tzs55wj3rpcv4fry_bsm0000gn/T/ipykernel_15058/3144625303.py:34: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /Users/runner/work/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:821.)
  running_loss += float(loss) * len(y)
```

```text
эпоха 1 шаг 0/3125 loss 6.1206 acc 0.0312 прошло 0 с
```

```text
эпоха 1 шаг 500/3125 loss 2.5795 acc 0.5709 прошло 138 с
```

```text
эпоха 1 шаг 1000/3125 loss 2.3381 acc 0.6201 прошло 277 с
```

```text
эпоха 1 шаг 1500/3125 loss 2.2221 acc 0.6473 прошло 403 с
```

```text
эпоха 1 шаг 2000/3125 loss 2.1554 acc 0.6627 прошло 530 с
```

```text
эпоха 1 шаг 2500/3125 loss 2.1063 acc 0.6743 прошло 658 с
```

```text
эпоха 1 шаг 3000/3125 loss 2.0681 acc 0.6834 прошло 786 с
```

```text
Эпоха 1: loss 2.0592 | train acc 0.6853 | 818 с
```

```text
  0%|          | 0/157 [00:00<?, ?it/s]
```

```text
batch accuracy 0.71875:   0%|          | 0/157 [00:00<?, ?it/s]
```

```text
batch accuracy 0.71875:   1%|          | 1/157 [00:00<00:32,  4.76it/s]
```

```text
batch accuracy 0.76562:   1%|          | 1/157 [00:00<00:32,  4.76it/s]
```

```text
batch accuracy 0.76562:   1%|▏         | 2/157 [00:00<00:31,  4.95it/s]
```

```text
batch accuracy 0.75000:   1%|▏         | 2/157 [00:00<00:31,  4.95it/s]
```

```text
batch accuracy 0.75000:   2%|▏         | 3/157 [00:00<00:30,  5.02it/s]
```

```text
batch accuracy 0.71875:   2%|▏         | 3/157 [00:00<00:30,  5.02it/s]
```

```text
batch accuracy 0.71875:   3%|▎         | 4/157 [00:00<00:30,  5.05it/s]
```

```text
batch accuracy 0.73438:   3%|▎         | 4/157 [00:00<00:30,  5.05it/s]
```

```text
batch accuracy 0.73438:   3%|▎         | 5/157 [00:00<00:29,  5.07it/s]
```

```text
batch accuracy 0.74479:   3%|▎         | 5/157 [00:01<00:29,  5.07it/s]
```

```text
batch accuracy 0.74479:   4%|▍         | 6/157 [00:01<00:29,  5.06it/s]
```

```text
batch accuracy 0.75223:   4%|▍         | 6/157 [00:01<00:29,  5.06it/s]
```

```text
batch accuracy 0.75223:   4%|▍         | 7/157 [00:01<00:29,  5.07it/s]
```

```text
batch accuracy 0.75586:   4%|▍         | 7/157 [00:01<00:29,  5.07it/s]
```

```text
batch accuracy 0.75586:   5%|▌         | 8/157 [00:01<00:29,  5.07it/s]
```

```text
batch accuracy 0.75174:   5%|▌         | 8/157 [00:01<00:29,  5.07it/s]
```

```text
batch accuracy 0.75174:   6%|▌         | 9/157 [00:01<00:29,  5.05it/s]
```

```text
batch accuracy 0.75000:   6%|▌         | 9/157 [00:01<00:29,  5.05it/s]
```

```text
batch accuracy 0.75000:   6%|▋         | 10/157 [00:01<00:29,  5.04it/s]
```

```text
batch accuracy 0.75284:   6%|▋         | 10/157 [00:02<00:29,  5.04it/s]
```

```text
batch accuracy 0.75284:   7%|▋         | 11/157 [00:02<00:29,  5.03it/s]
```

```text
batch accuracy 0.75391:   7%|▋         | 11/157 [00:02<00:29,  5.03it/s]
```

```text
batch accuracy 0.75391:   8%|▊         | 12/157 [00:02<00:28,  5.02it/s]
```

```text
batch accuracy 0.75481:   8%|▊         | 12/157 [00:02<00:28,  5.02it/s]
```

```text
batch accuracy 0.75481:   8%|▊         | 13/157 [00:02<00:28,  5.01it/s]
```

```text
batch accuracy 0.75893:   8%|▊         | 13/157 [00:02<00:28,  5.01it/s]
```

```text
batch accuracy 0.75893:   9%|▉         | 14/157 [00:02<00:28,  5.00it/s]
```

```text
batch accuracy 0.75833:   9%|▉         | 14/157 [00:02<00:28,  5.00it/s]
```

```text
batch accuracy 0.75833:  10%|▉         | 15/157 [00:02<00:28,  4.99it/s]
```

```text
batch accuracy 0.75586:  10%|▉         | 15/157 [00:03<00:28,  4.99it/s]
```

```text
batch accuracy 0.75586:  10%|█         | 16/157 [00:03<00:28,  4.97it/s]
```

```text
batch accuracy 0.75643:  10%|█         | 16/157 [00:03<00:28,  4.97it/s]
```

```text
batch accuracy 0.75643:  11%|█         | 17/157 [00:03<00:28,  4.96it/s]
```

```text
batch accuracy 0.75347:  11%|█         | 17/157 [00:03<00:28,  4.96it/s]
```

```text
batch accuracy 0.75347:  11%|█▏        | 18/157 [00:03<00:28,  4.95it/s]
```

```text
batch accuracy 0.75329:  11%|█▏        | 18/157 [00:03<00:28,  4.95it/s]
```

```text
batch accuracy 0.75329:  12%|█▏        | 19/157 [00:03<00:27,  4.94it/s]
```

```text
batch accuracy 0.75391:  12%|█▏        | 19/157 [00:04<00:27,  4.94it/s]
```

```text
batch accuracy 0.75391:  13%|█▎        | 20/157 [00:04<00:27,  4.93it/s]
```

```text
batch accuracy 0.75446:  13%|█▎        | 20/157 [00:04<00:27,  4.93it/s]
```

```text
batch accuracy 0.75446:  13%|█▎        | 21/157 [00:04<00:27,  4.92it/s]
```

```text
batch accuracy 0.75142:  13%|█▎        | 21/157 [00:04<00:27,  4.92it/s]
```

```text
batch accuracy 0.75142:  14%|█▍        | 22/157 [00:04<00:27,  4.91it/s]
```

```text
batch accuracy 0.75000:  14%|█▍        | 22/157 [00:04<00:27,  4.91it/s]
```

```text
batch accuracy 0.75000:  15%|█▍        | 23/157 [00:04<00:27,  4.91it/s]
```

```text
batch accuracy 0.75000:  15%|█▍        | 23/157 [00:04<00:27,  4.91it/s]
```

```text
batch accuracy 0.75000:  15%|█▌        | 24/157 [00:04<00:27,  4.91it/s]
```

```text
batch accuracy 0.74875:  15%|█▌        | 24/157 [00:05<00:27,  4.91it/s]
```

```text
batch accuracy 0.74875:  16%|█▌        | 25/157 [00:05<00:26,  4.90it/s]
```

```text
batch accuracy 0.74940:  16%|█▌        | 25/157 [00:05<00:26,  4.90it/s]
```

```text
batch accuracy 0.74940:  17%|█▋        | 26/157 [00:05<00:26,  4.90it/s]
```

```text
batch accuracy 0.75289:  17%|█▋        | 26/157 [00:05<00:26,  4.90it/s]
```

```text
batch accuracy 0.75289:  17%|█▋        | 27/157 [00:05<00:26,  4.89it/s]
```

```text
batch accuracy 0.75502:  17%|█▋        | 27/157 [00:05<00:26,  4.89it/s]
```

```text
batch accuracy 0.75502:  18%|█▊        | 28/157 [00:05<00:26,  4.88it/s]
```

```text
batch accuracy 0.75647:  18%|█▊        | 28/157 [00:05<00:26,  4.88it/s]
```

```text
batch accuracy 0.75647:  18%|█▊        | 29/157 [00:05<00:26,  4.87it/s]
```

```text
batch accuracy 0.75573:  18%|█▊        | 29/157 [00:06<00:26,  4.87it/s]
```

```text
batch accuracy 0.75573:  19%|█▉        | 30/157 [00:06<00:26,  4.87it/s]
```

```text
batch accuracy 0.75655:  19%|█▉        | 30/157 [00:06<00:26,  4.87it/s]
```

```text
batch accuracy 0.75655:  20%|█▉        | 31/157 [00:06<00:25,  4.86it/s]
```

```text
batch accuracy 0.75488:  20%|█▉        | 31/157 [00:06<00:25,  4.86it/s]
```

```text
batch accuracy 0.75488:  20%|██        | 32/157 [00:06<00:25,  4.84it/s]
```

```text
batch accuracy 0.75379:  20%|██        | 32/157 [00:06<00:25,  4.84it/s]
```

```text
batch accuracy 0.75379:  21%|██        | 33/157 [00:06<00:25,  4.84it/s]
```

```text
batch accuracy 0.75506:  21%|██        | 33/157 [00:06<00:25,  4.84it/s]
```

```text
batch accuracy 0.75506:  22%|██▏       | 34/157 [00:06<00:25,  4.84it/s]
```

```text
batch accuracy 0.75536:  22%|██▏       | 34/157 [00:07<00:25,  4.84it/s]
```

```text
batch accuracy 0.75536:  22%|██▏       | 35/157 [00:07<00:25,  4.83it/s]
```

```text
batch accuracy 0.75694:  22%|██▏       | 35/157 [00:07<00:25,  4.83it/s]
```

```text
batch accuracy 0.75694:  23%|██▎       | 36/157 [00:07<00:25,  4.82it/s]
```

```text
batch accuracy 0.75633:  23%|██▎       | 36/157 [00:07<00:25,  4.82it/s]
```

```text
batch accuracy 0.75633:  24%|██▎       | 37/157 [00:07<00:24,  4.82it/s]
```

```text
batch accuracy 0.75329:  24%|██▎       | 37/157 [00:07<00:24,  4.82it/s]
```

```text
batch accuracy 0.75329:  24%|██▍       | 38/157 [00:07<00:24,  4.82it/s]
```

```text
batch accuracy 0.75361:  24%|██▍       | 38/157 [00:07<00:24,  4.82it/s]
```

```text
batch accuracy 0.75361:  25%|██▍       | 39/157 [00:07<00:24,  4.82it/s]
```

```text
batch accuracy 0.75195:  25%|██▍       | 39/157 [00:08<00:24,  4.82it/s]
```

```text
batch accuracy 0.75195:  25%|██▌       | 40/157 [00:08<00:24,  4.82it/s]
```

```text
batch accuracy 0.75152:  25%|██▌       | 40/157 [00:08<00:24,  4.82it/s]
```

```text
batch accuracy 0.75152:  26%|██▌       | 41/157 [00:08<00:24,  4.82it/s]
```

```text
batch accuracy 0.75112:  26%|██▌       | 41/157 [00:08<00:24,  4.82it/s]
```

```text
batch accuracy 0.75112:  27%|██▋       | 42/157 [00:08<00:23,  4.81it/s]
```

```text
batch accuracy 0.75218:  27%|██▋       | 42/157 [00:08<00:23,  4.81it/s]
```

```text
batch accuracy 0.75218:  27%|██▋       | 43/157 [00:08<00:23,  4.81it/s]
```

```text
batch accuracy 0.75284:  27%|██▋       | 43/157 [00:08<00:23,  4.81it/s]
```

```text
batch accuracy 0.75284:  28%|██▊       | 44/157 [00:08<00:23,  4.80it/s]
```

```text
batch accuracy 0.75243:  28%|██▊       | 44/157 [00:09<00:23,  4.80it/s]
```

```text
batch accuracy 0.75243:  29%|██▊       | 45/157 [00:09<00:23,  4.79it/s]
```

```text
batch accuracy 0.75442:  29%|██▊       | 45/157 [00:09<00:23,  4.79it/s]
```

```text
batch accuracy 0.75442:  29%|██▉       | 46/157 [00:09<00:23,  4.79it/s]
```

```text
batch accuracy 0.75432:  29%|██▉       | 46/157 [00:09<00:23,  4.79it/s]
```

```text
batch accuracy 0.75432:  30%|██▉       | 47/157 [00:09<00:22,  4.79it/s]
```

```text
batch accuracy 0.75163:  30%|██▉       | 47/157 [00:09<00:22,  4.79it/s]
```

```text
batch accuracy 0.75163:  31%|███       | 48/157 [00:09<00:22,  4.79it/s]
```

```text
batch accuracy 0.75319:  31%|███       | 48/157 [00:10<00:22,  4.79it/s]
```

```text
batch accuracy 0.75319:  31%|███       | 49/157 [00:10<00:22,  4.80it/s]
```

```text
batch accuracy 0.75344:  31%|███       | 49/157 [00:10<00:22,  4.80it/s]
```

```text
batch accuracy 0.75344:  32%|███▏      | 50/157 [00:10<00:22,  4.79it/s]
```

```text
batch accuracy 0.75184:  32%|███▏      | 50/157 [00:10<00:22,  4.79it/s]
```

```text
batch accuracy 0.75184:  32%|███▏      | 51/157 [00:10<00:22,  4.79it/s]
```

```text
batch accuracy 0.75300:  32%|███▏      | 51/157 [00:10<00:22,  4.79it/s]
```

```text
batch accuracy 0.75300:  33%|███▎      | 52/157 [00:10<00:21,  4.80it/s]
```

```text
batch accuracy 0.75560:  33%|███▎      | 52/157 [00:10<00:21,  4.80it/s]
```

```text
batch accuracy 0.75560:  34%|███▍      | 53/157 [00:10<00:21,  4.79it/s]
```

```text
batch accuracy 0.75550:  34%|███▍      | 53/157 [00:11<00:21,  4.79it/s]
```

```text
batch accuracy 0.75550:  34%|███▍      | 54/157 [00:11<00:21,  4.79it/s]
```

```text
batch accuracy 0.75625:  34%|███▍      | 54/157 [00:11<00:21,  4.79it/s]
```

```text
batch accuracy 0.75625:  35%|███▌      | 55/157 [00:11<00:21,  4.80it/s]
```

```text
batch accuracy 0.75698:  35%|███▌      | 55/157 [00:11<00:21,  4.80it/s]
```

```text
batch accuracy 0.75698:  36%|███▌      | 56/157 [00:11<00:21,  4.79it/s]
```

```text
batch accuracy 0.75685:  36%|███▌      | 56/157 [00:11<00:21,  4.79it/s]
```

```text
batch accuracy 0.75685:  36%|███▋      | 57/157 [00:11<00:20,  4.79it/s]
```

```text
batch accuracy 0.75620:  36%|███▋      | 57/157 [00:11<00:20,  4.79it/s]
```

```text
batch accuracy 0.75620:  37%|███▋      | 58/157 [00:11<00:20,  4.79it/s]
```

```text
batch accuracy 0.75715:  37%|███▋      | 58/157 [00:12<00:20,  4.79it/s]
```

```text
batch accuracy 0.75715:  38%|███▊      | 59/157 [00:12<00:20,  4.80it/s]
```

```text
batch accuracy 0.75781:  38%|███▊      | 59/157 [00:12<00:20,  4.80it/s]
```

```text
batch accuracy 0.75781:  38%|███▊      | 60/157 [00:12<00:20,  4.79it/s]
```

```text
batch accuracy 0.75820:  38%|███▊      | 60/157 [00:12<00:20,  4.79it/s]
```

```text
batch accuracy 0.75820:  39%|███▉      | 61/157 [00:12<00:20,  4.79it/s]
```

```text
batch accuracy 0.75857:  39%|███▉      | 61/157 [00:12<00:20,  4.79it/s]
```

```text
batch accuracy 0.75857:  39%|███▉      | 62/157 [00:12<00:19,  4.80it/s]
```

```text
batch accuracy 0.75967:  39%|███▉      | 62/157 [00:12<00:19,  4.80it/s]
```

```text
batch accuracy 0.75967:  40%|████      | 63/157 [00:12<00:19,  4.79it/s]
```

```text
batch accuracy 0.75928:  40%|████      | 63/157 [00:13<00:19,  4.79it/s]
```

```text
batch accuracy 0.75928:  41%|████      | 64/157 [00:13<00:19,  4.79it/s]
```

```text
batch accuracy 0.75913:  41%|████      | 64/157 [00:13<00:19,  4.79it/s]
```

```text
batch accuracy 0.75913:  41%|████▏     | 65/157 [00:13<00:19,  4.79it/s]
```

```text
batch accuracy 0.75829:  41%|████▏     | 65/157 [00:13<00:19,  4.79it/s]
```

```text
batch accuracy 0.75829:  42%|████▏     | 66/157 [00:13<00:19,  4.79it/s]
```

```text
batch accuracy 0.75910:  42%|████▏     | 66/157 [00:13<00:19,  4.79it/s]
```

```text
batch accuracy 0.75910:  43%|████▎     | 67/157 [00:13<00:18,  4.78it/s]
```

```text
batch accuracy 0.75896:  43%|████▎     | 67/157 [00:13<00:18,  4.78it/s]
```

```text
batch accuracy 0.75896:  43%|████▎     | 68/157 [00:13<00:18,  4.79it/s]
```

```text
batch accuracy 0.75906:  43%|████▎     | 68/157 [00:14<00:18,  4.79it/s]
```

```text
batch accuracy 0.75906:  44%|████▍     | 69/157 [00:14<00:18,  4.79it/s]
```

```text
batch accuracy 0.75960:  44%|████▍     | 69/157 [00:14<00:18,  4.79it/s]
```

```text
batch accuracy 0.75960:  45%|████▍     | 70/157 [00:14<00:18,  4.79it/s]
```

```text
batch accuracy 0.76078:  45%|████▍     | 70/157 [00:14<00:18,  4.79it/s]
```

```text
batch accuracy 0.76078:  45%|████▌     | 71/157 [00:14<00:17,  4.78it/s]
```

```text
batch accuracy 0.75998:  45%|████▌     | 71/157 [00:14<00:17,  4.78it/s]
```

```text
batch accuracy 0.75998:  46%|████▌     | 72/157 [00:14<00:17,  4.79it/s]
```

```text
batch accuracy 0.75963:  46%|████▌     | 72/157 [00:15<00:17,  4.79it/s]
```

```text
batch accuracy 0.75963:  46%|████▋     | 73/157 [00:15<00:17,  4.79it/s]
```

```text
batch accuracy 0.76035:  46%|████▋     | 73/157 [00:15<00:17,  4.79it/s]
```

```text
batch accuracy 0.76035:  47%|████▋     | 74/157 [00:15<00:17,  4.79it/s]
```

```text
batch accuracy 0.76000:  47%|████▋     | 74/157 [00:15<00:17,  4.79it/s]
```

```text
batch accuracy 0.76000:  48%|████▊     | 75/157 [00:15<00:17,  4.79it/s]
```

```text
batch accuracy 0.75966:  48%|████▊     | 75/157 [00:15<00:17,  4.79it/s]
```

```text
batch accuracy 0.75966:  48%|████▊     | 76/157 [00:15<00:16,  4.80it/s]
```

```text
batch accuracy 0.75913:  48%|████▊     | 76/157 [00:15<00:16,  4.80it/s]
```

```text
batch accuracy 0.75913:  49%|████▉     | 77/157 [00:15<00:16,  4.80it/s]
```

```text
batch accuracy 0.75801:  49%|████▉     | 77/157 [00:16<00:16,  4.80it/s]
```

```text
batch accuracy 0.75801:  50%|████▉     | 78/157 [00:16<00:16,  4.80it/s]
```

```text
batch accuracy 0.75791:  50%|████▉     | 78/157 [00:16<00:16,  4.80it/s]
```

```text
batch accuracy 0.75791:  50%|█████     | 79/157 [00:16<00:16,  4.80it/s]
```

```text
batch accuracy 0.75742:  50%|█████     | 79/157 [00:16<00:16,  4.80it/s]
```

```text
batch accuracy 0.75742:  51%|█████     | 80/157 [00:16<00:16,  4.80it/s]
```

```text
batch accuracy 0.75849:  51%|█████     | 80/157 [00:16<00:16,  4.80it/s]
```

```text
batch accuracy 0.75849:  52%|█████▏    | 81/157 [00:16<00:15,  4.80it/s]
```

```text
batch accuracy 0.75896:  52%|█████▏    | 81/157 [00:16<00:15,  4.80it/s]
```

```text
batch accuracy 0.75896:  52%|█████▏    | 82/157 [00:16<00:15,  4.80it/s]
```

```text
batch accuracy 0.75847:  52%|█████▏    | 82/157 [00:17<00:15,  4.80it/s]
```

```text
batch accuracy 0.75847:  53%|█████▎    | 83/157 [00:17<00:15,  4.80it/s]
```

```text
batch accuracy 0.75818:  53%|█████▎    | 83/157 [00:17<00:15,  4.80it/s]
```

```text
batch accuracy 0.75818:  54%|█████▎    | 84/157 [00:17<00:15,  4.80it/s]
```

```text
batch accuracy 0.75772:  54%|█████▎    | 84/157 [00:17<00:15,  4.80it/s]
```

```text
batch accuracy 0.75772:  54%|█████▍    | 85/157 [00:17<00:15,  4.80it/s]
```

```text
batch accuracy 0.75799:  54%|█████▍    | 85/157 [00:17<00:15,  4.80it/s]
```

```text
batch accuracy 0.75799:  55%|█████▍    | 86/157 [00:17<00:14,  4.79it/s]
```

```text
batch accuracy 0.75736:  55%|█████▍    | 86/157 [00:17<00:14,  4.79it/s]
```

```text
batch accuracy 0.75736:  55%|█████▌    | 87/157 [00:17<00:14,  4.80it/s]
```

```text
batch accuracy 0.75692:  55%|█████▌    | 87/157 [00:18<00:14,  4.80it/s]
```

```text
batch accuracy 0.75692:  56%|█████▌    | 88/157 [00:18<00:14,  4.80it/s]
```

```text
batch accuracy 0.75685:  56%|█████▌    | 88/157 [00:18<00:14,  4.80it/s]
```

```text
batch accuracy 0.75685:  57%|█████▋    | 89/157 [00:18<00:14,  4.80it/s]
```

```text
batch accuracy 0.75781:  57%|█████▋    | 89/157 [00:18<00:14,  4.80it/s]
```

```text
batch accuracy 0.75781:  57%|█████▋    | 90/157 [00:18<00:13,  4.79it/s]
```

```text
batch accuracy 0.75704:  57%|█████▋    | 90/157 [00:18<00:13,  4.79it/s]
```

```text
batch accuracy 0.75704:  58%|█████▊    | 91/157 [00:18<00:13,  4.79it/s]
```

```text
batch accuracy 0.75645:  58%|█████▊    | 91/157 [00:18<00:13,  4.79it/s]
```

```text
batch accuracy 0.75645:  59%|█████▊    | 92/157 [00:18<00:13,  4.79it/s]
```

```text
batch accuracy 0.75655:  59%|█████▊    | 92/157 [00:19<00:13,  4.79it/s]
```

```text
batch accuracy 0.75655:  59%|█████▉    | 93/157 [00:19<00:13,  4.80it/s]
```

```text
batch accuracy 0.75665:  59%|█████▉    | 93/157 [00:19<00:13,  4.80it/s]
```

```text
batch accuracy 0.75665:  60%|█████▉    | 94/157 [00:19<00:13,  4.79it/s]
```

```text
batch accuracy 0.75724:  60%|█████▉    | 94/157 [00:19<00:13,  4.79it/s]
```

```text
batch accuracy 0.75724:  61%|██████    | 95/157 [00:19<00:12,  4.80it/s]
```

```text
batch accuracy 0.75814:  61%|██████    | 95/157 [00:19<00:12,  4.80it/s]
```

```text
batch accuracy 0.75814:  61%|██████    | 96/157 [00:19<00:12,  4.80it/s]
```

```text
batch accuracy 0.75886:  61%|██████    | 96/157 [00:20<00:12,  4.80it/s]
```

```text
batch accuracy 0.75886:  62%|██████▏   | 97/157 [00:20<00:12,  4.80it/s]
```

```text
batch accuracy 0.75989:  62%|██████▏   | 97/157 [00:20<00:12,  4.80it/s]
```

```text
batch accuracy 0.75989:  62%|██████▏   | 98/157 [00:20<00:12,  4.80it/s]
```

```text
batch accuracy 0.76042:  62%|██████▏   | 98/157 [00:20<00:12,  4.80it/s]
```

```text
batch accuracy 0.76042:  63%|██████▎   | 99/157 [00:20<00:12,  4.79it/s]
```

```text
batch accuracy 0.76078:  63%|██████▎   | 99/157 [00:20<00:12,  4.79it/s]
```

```text
batch accuracy 0.76078:  64%|██████▎   | 100/157 [00:20<00:11,  4.79it/s]
```

```text
batch accuracy 0.76067:  64%|██████▎   | 100/157 [00:20<00:11,  4.79it/s]
```

```text
batch accuracy 0.76067:  64%|██████▍   | 101/157 [00:20<00:11,  4.79it/s]
```

```text
batch accuracy 0.76042:  64%|██████▍   | 101/157 [00:21<00:11,  4.79it/s]
```

```text
batch accuracy 0.76042:  65%|██████▍   | 102/157 [00:21<00:11,  4.78it/s]
```

```text
batch accuracy 0.76047:  65%|██████▍   | 102/157 [00:21<00:11,  4.78it/s]
```

```text
batch accuracy 0.76047:  66%|██████▌   | 103/157 [00:21<00:11,  4.79it/s]
```

```text
batch accuracy 0.76052:  66%|██████▌   | 103/157 [00:21<00:11,  4.79it/s]
```

```text
batch accuracy 0.76052:  66%|██████▌   | 104/157 [00:21<00:11,  4.78it/s]
```

```text
batch accuracy 0.76131:  66%|██████▌   | 104/157 [00:21<00:11,  4.78it/s]
```

```text
batch accuracy 0.76131:  67%|██████▋   | 105/157 [00:21<00:10,  4.78it/s]
```

```text
batch accuracy 0.76135:  67%|██████▋   | 105/157 [00:21<00:10,  4.78it/s]
```

```text
batch accuracy 0.76135:  68%|██████▊   | 106/157 [00:21<00:10,  4.78it/s]
```

```text
batch accuracy 0.76139:  68%|██████▊   | 106/157 [00:22<00:10,  4.78it/s]
```

```text
batch accuracy 0.76139:  68%|██████▊   | 107/157 [00:22<00:10,  4.79it/s]
```

```text
batch accuracy 0.76244:  68%|██████▊   | 107/157 [00:22<00:10,  4.79it/s]
```

```text
batch accuracy 0.76244:  69%|██████▉   | 108/157 [00:22<00:10,  4.80it/s]
```

```text
batch accuracy 0.76347:  69%|██████▉   | 108/157 [00:22<00:10,  4.80it/s]
```

```text
batch accuracy 0.76347:  69%|██████▉   | 109/157 [00:22<00:10,  4.80it/s]
```

```text
batch accuracy 0.76335:  69%|██████▉   | 109/157 [00:22<00:10,  4.80it/s]
```

```text
batch accuracy 0.76335:  70%|███████   | 110/157 [00:22<00:09,  4.80it/s]
```

```text
batch accuracy 0.76351:  70%|███████   | 110/157 [00:22<00:09,  4.80it/s]
```

```text
batch accuracy 0.76351:  71%|███████   | 111/157 [00:22<00:09,  4.80it/s]
```

```text
batch accuracy 0.76381:  71%|███████   | 111/157 [00:23<00:09,  4.80it/s]
```

```text
batch accuracy 0.76381:  71%|███████▏  | 112/157 [00:23<00:09,  4.80it/s]
```

```text
batch accuracy 0.76424:  71%|███████▏  | 112/157 [00:23<00:09,  4.80it/s]
```

```text
batch accuracy 0.76424:  72%|███████▏  | 113/157 [00:23<00:09,  4.81it/s]
```

```text
batch accuracy 0.76521:  72%|███████▏  | 113/157 [00:23<00:09,  4.81it/s]
```

```text
batch accuracy 0.76521:  73%|███████▎  | 114/157 [00:23<00:08,  4.81it/s]
```

```text
batch accuracy 0.76508:  73%|███████▎  | 114/157 [00:23<00:08,  4.81it/s]
```

```text
batch accuracy 0.76508:  73%|███████▎  | 115/157 [00:23<00:08,  4.81it/s]
```

```text
batch accuracy 0.76468:  73%|███████▎  | 115/157 [00:23<00:08,  4.81it/s]
```

```text
batch accuracy 0.76468:  74%|███████▍  | 116/157 [00:23<00:08,  4.81it/s]
```

```text
batch accuracy 0.76402:  74%|███████▍  | 116/157 [00:24<00:08,  4.81it/s]
```

```text
batch accuracy 0.76402:  75%|███████▍  | 117/157 [00:24<00:08,  4.81it/s]
```

```text
batch accuracy 0.76390:  75%|███████▍  | 117/157 [00:24<00:08,  4.81it/s]
```

```text
batch accuracy 0.76390:  75%|███████▌  | 118/157 [00:24<00:08,  4.81it/s]
```

```text
batch accuracy 0.76366:  75%|███████▌  | 118/157 [00:24<00:08,  4.81it/s]
```

```text
batch accuracy 0.76366:  76%|███████▌  | 119/157 [00:24<00:07,  4.81it/s]
```

```text
batch accuracy 0.76354:  76%|███████▌  | 119/157 [00:24<00:07,  4.81it/s]
```

```text
batch accuracy 0.76354:  76%|███████▋  | 120/157 [00:24<00:07,  4.82it/s]
```

```text
batch accuracy 0.76382:  76%|███████▋  | 120/157 [00:25<00:07,  4.82it/s]
```

```text
batch accuracy 0.76382:  77%|███████▋  | 121/157 [00:25<00:07,  4.82it/s]
```

```text
batch accuracy 0.76409:  77%|███████▋  | 121/157 [00:25<00:07,  4.82it/s]
```

```text
batch accuracy 0.76409:  78%|███████▊  | 122/157 [00:25<00:07,  4.81it/s]
```

```text
batch accuracy 0.76423:  78%|███████▊  | 122/157 [00:25<00:07,  4.81it/s]
```

```text
batch accuracy 0.76423:  78%|███████▊  | 123/157 [00:25<00:07,  4.81it/s]
```

```text
batch accuracy 0.76373:  78%|███████▊  | 123/157 [00:25<00:07,  4.81it/s]
```

```text
batch accuracy 0.76373:  79%|███████▉  | 124/157 [00:25<00:06,  4.81it/s]
```

```text
batch accuracy 0.76438:  79%|███████▉  | 124/157 [00:25<00:06,  4.81it/s]
```

```text
batch accuracy 0.76438:  80%|███████▉  | 125/157 [00:25<00:06,  4.82it/s]
```

```text
batch accuracy 0.76414:  80%|███████▉  | 125/157 [00:26<00:06,  4.82it/s]
```

```text
batch accuracy 0.76414:  80%|████████  | 126/157 [00:26<00:06,  4.82it/s]
```

```text
batch accuracy 0.76415:  80%|████████  | 126/157 [00:26<00:06,  4.82it/s]
```

```text
batch accuracy 0.76415:  81%|████████  | 127/157 [00:26<00:06,  4.82it/s]
```

```text
batch accuracy 0.76404:  81%|████████  | 127/157 [00:26<00:06,  4.82it/s]
```

```text
batch accuracy 0.76404:  82%|████████▏ | 128/157 [00:26<00:06,  4.82it/s]
```

```text
batch accuracy 0.76344:  82%|████████▏ | 128/157 [00:26<00:06,  4.82it/s]
```

```text
batch accuracy 0.76344:  82%|████████▏ | 129/157 [00:26<00:05,  4.83it/s]
```

```text
batch accuracy 0.76358:  82%|████████▏ | 129/157 [00:26<00:05,  4.83it/s]
```

```text
batch accuracy 0.76358:  83%|████████▎ | 130/157 [00:26<00:05,  4.83it/s]
```

```text
batch accuracy 0.76396:  83%|████████▎ | 130/157 [00:27<00:05,  4.83it/s]
```

```text
batch accuracy 0.76396:  83%|████████▎ | 131/157 [00:27<00:05,  4.84it/s]
```

```text
batch accuracy 0.76338:  83%|████████▎ | 131/157 [00:27<00:05,  4.84it/s]
```

```text
batch accuracy 0.76338:  84%|████████▍ | 132/157 [00:27<00:05,  4.83it/s]
```

```text
batch accuracy 0.76304:  84%|████████▍ | 132/157 [00:27<00:05,  4.83it/s]
```

```text
batch accuracy 0.76304:  85%|████████▍ | 133/157 [00:27<00:04,  4.83it/s]
```

```text
batch accuracy 0.76271:  85%|████████▍ | 133/157 [00:27<00:04,  4.83it/s]
```

```text
batch accuracy 0.76271:  85%|████████▌ | 134/157 [00:27<00:04,  4.82it/s]
```

```text
batch accuracy 0.76250:  85%|████████▌ | 134/157 [00:27<00:04,  4.82it/s]
```

```text
batch accuracy 0.76250:  86%|████████▌ | 135/157 [00:27<00:04,  4.82it/s]
```

```text
batch accuracy 0.76229:  86%|████████▌ | 135/157 [00:28<00:04,  4.82it/s]
```

```text
batch accuracy 0.76229:  87%|████████▋ | 136/157 [00:28<00:04,  4.82it/s]
```

```text
batch accuracy 0.76163:  87%|████████▋ | 136/157 [00:28<00:04,  4.82it/s]
```

```text
batch accuracy 0.76163:  87%|████████▋ | 137/157 [00:28<00:04,  4.82it/s]
```

```text
batch accuracy 0.76155:  87%|████████▋ | 137/157 [00:28<00:04,  4.82it/s]
```

```text
batch accuracy 0.76155:  88%|████████▊ | 138/157 [00:28<00:03,  4.82it/s]
```

```text
batch accuracy 0.76214:  88%|████████▊ | 138/157 [00:28<00:03,  4.82it/s]
```

```text
batch accuracy 0.76214:  89%|████████▊ | 139/157 [00:28<00:03,  4.82it/s]
```

```text
batch accuracy 0.76205:  89%|████████▊ | 139/157 [00:28<00:03,  4.82it/s]
```

```text
batch accuracy 0.76205:  89%|████████▉ | 140/157 [00:28<00:03,  4.81it/s]
```

```text
batch accuracy 0.76230:  89%|████████▉ | 140/157 [00:29<00:03,  4.81it/s]
```

```text
batch accuracy 0.76230:  90%|████████▉ | 141/157 [00:29<00:03,  4.82it/s]
```

```text
batch accuracy 0.76254:  90%|████████▉ | 141/157 [00:29<00:03,  4.82it/s]
```

```text
batch accuracy 0.76254:  90%|█████████ | 142/157 [00:29<00:03,  4.82it/s]
```

```text
batch accuracy 0.76278:  90%|█████████ | 142/157 [00:29<00:03,  4.82it/s]
```

```text
batch accuracy 0.76278:  91%|█████████ | 143/157 [00:29<00:02,  4.81it/s]
```

```text
batch accuracy 0.76270:  91%|█████████ | 143/157 [00:29<00:02,  4.81it/s]
```

```text
batch accuracy 0.76270:  92%|█████████▏| 144/157 [00:29<00:02,  4.81it/s]
```

```text
batch accuracy 0.76347:  92%|█████████▏| 144/157 [00:29<00:02,  4.81it/s]
```

```text
batch accuracy 0.76347:  92%|█████████▏| 145/157 [00:29<00:02,  4.81it/s]
```

```text
batch accuracy 0.76338:  92%|█████████▏| 145/157 [00:30<00:02,  4.81it/s]
```

```text
batch accuracy 0.76338:  93%|█████████▎| 146/157 [00:30<00:02,  4.81it/s]
```

```text
batch accuracy 0.76318:  93%|█████████▎| 146/157 [00:30<00:02,  4.81it/s]
```

```text
batch accuracy 0.76318:  94%|█████████▎| 147/157 [00:30<00:02,  4.81it/s]
```

```text
batch accuracy 0.76362:  94%|█████████▎| 147/157 [00:30<00:02,  4.81it/s]
```

```text
batch accuracy 0.76362:  94%|█████████▍| 148/157 [00:30<00:01,  4.82it/s]
```

```text
batch accuracy 0.76384:  94%|█████████▍| 148/157 [00:30<00:01,  4.82it/s]
```

```text
batch accuracy 0.76384:  95%|█████████▍| 149/157 [00:30<00:01,  4.82it/s]
```

```text
batch accuracy 0.76417:  95%|█████████▍| 149/157 [00:31<00:01,  4.82it/s]
```

```text
batch accuracy 0.76417:  96%|█████████▌| 150/157 [00:31<00:01,  4.81it/s]
```

```text
batch accuracy 0.76428:  96%|█████████▌| 150/157 [00:31<00:01,  4.81it/s]
```

```text
batch accuracy 0.76428:  96%|█████████▌| 151/157 [00:31<00:01,  4.81it/s]
```

```text
batch accuracy 0.76460:  96%|█████████▌| 151/157 [00:31<00:01,  4.81it/s]
```

```text
batch accuracy 0.76460:  97%|█████████▋| 152/157 [00:31<00:01,  4.81it/s]
```

```text
batch accuracy 0.76440:  97%|█████████▋| 152/157 [00:31<00:01,  4.81it/s]
```

```text
batch accuracy 0.76440:  97%|█████████▋| 153/157 [00:31<00:00,  4.81it/s]
```

```text
batch accuracy 0.76451:  97%|█████████▋| 153/157 [00:31<00:00,  4.81it/s]
```

```text
batch accuracy 0.76451:  98%|█████████▊| 154/157 [00:31<00:00,  4.81it/s]
```

```text
batch accuracy 0.76431:  98%|█████████▊| 154/157 [00:32<00:00,  4.81it/s]
```

```text
batch accuracy 0.76431:  99%|█████████▊| 155/157 [00:32<00:00,  4.82it/s]
```

```text
batch accuracy 0.76422:  99%|█████████▊| 155/157 [00:32<00:00,  4.82it/s]
```

```text
batch accuracy 0.76422:  99%|█████████▉| 156/157 [00:32<00:00,  4.81it/s]
```

```text
batch accuracy 0.76430:  99%|█████████▉| 156/157 [00:32<00:00,  4.81it/s]
```

```text
batch accuracy 0.76430: 100%|██████████| 157/157 [00:32<00:00,  4.85it/s]
```

```text
Эпоха 1: val top-1 = 0.7643
```


## Ячейка 14

```python
epoch = 2
avg_loss, train_acc, secs = train_one_epoch(epoch)
print(f"Эпоха {epoch}: loss {avg_loss:.4f} | train acc {train_acc:.4f} | {secs:.0f} с")
val_acc = ImageNetEvaluate(val_loader, net, DEVICE).evaluate()
print(f"Эпоха {epoch}: val top-1 = {val_acc:.4f}")
history.append({"epoch": epoch, "loss": avg_loss, "train_acc": train_acc,
                "val_acc": val_acc, "seconds": secs})
save_checkpoint(epoch)
```

```text
эпоха 2 шаг 0/3125 loss 1.7248 acc 0.7500 прошло 0 с
```

```text
эпоха 2 шаг 500/3125 loss 1.7553 acc 0.7616 прошло 146 с
```

```text
эпоха 2 шаг 1000/3125 loss 1.7521 acc 0.7626 прошло 288 с
```

```text
эпоха 2 шаг 1500/3125 loss 1.7439 acc 0.7650 прошло 427 с
```

```text
эпоха 2 шаг 2000/3125 loss 1.7323 acc 0.7679 прошло 568 с
```

```text
эпоха 2 шаг 2500/3125 loss 1.7215 acc 0.7709 прошло 711 с
```

```text
эпоха 2 шаг 3000/3125 loss 1.7091 acc 0.7740 прошло 857 с
```

```text
Эпоха 2: loss 1.7057 | train acc 0.7748 | 894 с
```

```text
  0%|          | 0/157 [00:00<?, ?it/s]
```

```text
batch accuracy 0.85938:   0%|          | 0/157 [00:00<?, ?it/s]
```

```text
batch accuracy 0.85938:   1%|          | 1/157 [00:00<00:34,  4.58it/s]
```

```text
batch accuracy 0.85938:   1%|          | 1/157 [00:00<00:34,  4.58it/s]
```

```text
batch accuracy 0.85938:   1%|▏         | 2/157 [00:00<00:33,  4.58it/s]
```

```text
batch accuracy 0.84896:   1%|▏         | 2/157 [00:00<00:33,  4.58it/s]
```

```text
batch accuracy 0.84896:   2%|▏         | 3/157 [00:00<00:33,  4.60it/s]
```

```text
batch accuracy 0.80469:   2%|▏         | 3/157 [00:00<00:33,  4.60it/s]
```

```text
batch accuracy 0.80469:   3%|▎         | 4/157 [00:00<00:34,  4.44it/s]
```

```text
batch accuracy 0.81563:   3%|▎         | 4/157 [00:01<00:34,  4.44it/s]
```

```text
batch accuracy 0.81563:   3%|▎         | 5/157 [00:01<00:34,  4.39it/s]
```

```text
batch accuracy 0.81250:   3%|▎         | 5/157 [00:01<00:34,  4.39it/s]
```

```text
batch accuracy 0.81250:   4%|▍         | 6/157 [00:01<00:34,  4.43it/s]
```

```text
batch accuracy 0.80804:   4%|▍         | 6/157 [00:01<00:34,  4.43it/s]
```

```text
batch accuracy 0.80804:   4%|▍         | 7/157 [00:01<00:33,  4.46it/s]
```

```text
batch accuracy 0.81250:   4%|▍         | 7/157 [00:01<00:33,  4.46it/s]
```

```text
batch accuracy 0.81250:   5%|▌         | 8/157 [00:01<00:33,  4.48it/s]
```

```text
batch accuracy 0.80729:   5%|▌         | 8/157 [00:02<00:33,  4.48it/s]
```

```text
batch accuracy 0.80729:   6%|▌         | 9/157 [00:02<00:32,  4.49it/s]
```

```text
batch accuracy 0.80312:   6%|▌         | 9/157 [00:02<00:32,  4.49it/s]
```

```text
batch accuracy 0.80312:   6%|▋         | 10/157 [00:02<00:32,  4.48it/s]
```

```text
batch accuracy 0.80256:   6%|▋         | 10/157 [00:02<00:32,  4.48it/s]
```

```text
batch accuracy 0.80256:   7%|▋         | 11/157 [00:02<00:32,  4.45it/s]
```

```text
batch accuracy 0.80599:   7%|▋         | 11/157 [00:02<00:32,  4.45it/s]
```

```text
batch accuracy 0.80599:   8%|▊         | 12/157 [00:02<00:33,  4.39it/s]
```

```text
batch accuracy 0.81010:   8%|▊         | 12/157 [00:02<00:33,  4.39it/s]
```

```text
batch accuracy 0.81010:   8%|▊         | 13/157 [00:02<00:33,  4.30it/s]
```

```text
batch accuracy 0.80804:   8%|▊         | 13/157 [00:03<00:33,  4.30it/s]
```

```text
batch accuracy 0.80804:   9%|▉         | 14/157 [00:03<00:33,  4.24it/s]
```

```text
batch accuracy 0.81042:   9%|▉         | 14/157 [00:03<00:33,  4.24it/s]
```

```text
batch accuracy 0.81042:  10%|▉         | 15/157 [00:03<00:33,  4.22it/s]
```

```text
batch accuracy 0.81250:  10%|▉         | 15/157 [00:03<00:33,  4.22it/s]
```

```text
batch accuracy 0.81250:  10%|█         | 16/157 [00:03<00:33,  4.21it/s]
```

```text
batch accuracy 0.80974:  10%|█         | 16/157 [00:03<00:33,  4.21it/s]
```

```text
batch accuracy 0.80974:  11%|█         | 17/157 [00:03<00:33,  4.21it/s]
```

```text
batch accuracy 0.80903:  11%|█         | 17/157 [00:04<00:33,  4.21it/s]
```

```text
batch accuracy 0.80903:  11%|█▏        | 18/157 [00:04<00:32,  4.22it/s]
```

```text
batch accuracy 0.81003:  11%|█▏        | 18/157 [00:04<00:32,  4.22it/s]
```

```text
batch accuracy 0.81003:  12%|█▏        | 19/157 [00:04<00:32,  4.21it/s]
```

```text
batch accuracy 0.80625:  12%|█▏        | 19/157 [00:04<00:32,  4.21it/s]
```

```text
batch accuracy 0.80625:  13%|█▎        | 20/157 [00:04<00:32,  4.19it/s]
```

```text
batch accuracy 0.80506:  13%|█▎        | 20/157 [00:04<00:32,  4.19it/s]
```

```text
batch accuracy 0.80506:  13%|█▎        | 21/157 [00:04<00:32,  4.17it/s]
```

```text
batch accuracy 0.79972:  13%|█▎        | 21/157 [00:05<00:32,  4.17it/s]
```

```text
batch accuracy 0.79972:  14%|█▍        | 22/157 [00:05<00:32,  4.17it/s]
```

```text
batch accuracy 0.79959:  14%|█▍        | 22/157 [00:05<00:32,  4.17it/s]
```

```text
batch accuracy 0.79959:  15%|█▍        | 23/157 [00:05<00:32,  4.16it/s]
```

```text
batch accuracy 0.79883:  15%|█▍        | 23/157 [00:05<00:32,  4.16it/s]
```

```text
batch accuracy 0.79883:  15%|█▌        | 24/157 [00:05<00:32,  4.15it/s]
```

```text
batch accuracy 0.79875:  15%|█▌        | 24/157 [00:05<00:32,  4.15it/s]
```

```text
batch accuracy 0.79875:  16%|█▌        | 25/157 [00:05<00:31,  4.15it/s]
```

```text
batch accuracy 0.79868:  16%|█▌        | 25/157 [00:06<00:31,  4.15it/s]
```

```text
batch accuracy 0.79868:  17%|█▋        | 26/157 [00:06<00:31,  4.15it/s]
```

```text
batch accuracy 0.80150:  17%|█▋        | 26/157 [00:06<00:31,  4.15it/s]
```

```text
batch accuracy 0.80150:  17%|█▋        | 27/157 [00:06<00:31,  4.15it/s]
```

```text
batch accuracy 0.80357:  17%|█▋        | 27/157 [00:06<00:31,  4.15it/s]
```

```text
batch accuracy 0.80357:  18%|█▊        | 28/157 [00:06<00:31,  4.15it/s]
```

```text
batch accuracy 0.80442:  18%|█▊        | 28/157 [00:06<00:31,  4.15it/s]
```

```text
batch accuracy 0.80442:  18%|█▊        | 29/157 [00:06<00:30,  4.14it/s]
```

```text
batch accuracy 0.80417:  18%|█▊        | 29/157 [00:07<00:30,  4.14it/s]
```

```text
batch accuracy 0.80417:  19%|█▉        | 30/157 [00:07<00:30,  4.15it/s]
```

```text
batch accuracy 0.80494:  19%|█▉        | 30/157 [00:07<00:30,  4.15it/s]
```

```text
batch accuracy 0.80494:  20%|█▉        | 31/157 [00:07<00:30,  4.16it/s]
```

```text
batch accuracy 0.80566:  20%|█▉        | 31/157 [00:07<00:30,  4.16it/s]
```

```text
batch accuracy 0.80566:  20%|██        | 32/157 [00:07<00:29,  4.17it/s]
```

```text
batch accuracy 0.80492:  20%|██        | 32/157 [00:07<00:29,  4.17it/s]
```

```text
batch accuracy 0.80492:  21%|██        | 33/157 [00:07<00:29,  4.20it/s]
```

```text
batch accuracy 0.80469:  21%|██        | 33/157 [00:07<00:29,  4.20it/s]
```

```text
batch accuracy 0.80469:  22%|██▏       | 34/157 [00:07<00:29,  4.20it/s]
```

```text
batch accuracy 0.80536:  22%|██▏       | 34/157 [00:08<00:29,  4.20it/s]
```

```text
batch accuracy 0.80536:  22%|██▏       | 35/157 [00:08<00:28,  4.21it/s]
```

```text
batch accuracy 0.80642:  22%|██▏       | 35/157 [00:08<00:28,  4.21it/s]
```

```text
batch accuracy 0.80642:  23%|██▎       | 36/157 [00:08<00:28,  4.22it/s]
```

```text
batch accuracy 0.80532:  23%|██▎       | 36/157 [00:08<00:28,  4.22it/s]
```

```text
batch accuracy 0.80532:  24%|██▎       | 37/157 [00:08<00:28,  4.23it/s]
```

```text
batch accuracy 0.80469:  24%|██▎       | 37/157 [00:08<00:28,  4.23it/s]
```

```text
batch accuracy 0.80469:  24%|██▍       | 38/157 [00:08<00:28,  4.24it/s]
```

```text
batch accuracy 0.80449:  24%|██▍       | 38/157 [00:09<00:28,  4.24it/s]
```

```text
batch accuracy 0.80449:  25%|██▍       | 39/157 [00:09<00:27,  4.25it/s]
```

```text
batch accuracy 0.80234:  25%|██▍       | 39/157 [00:09<00:27,  4.25it/s]
```

```text
batch accuracy 0.80234:  25%|██▌       | 40/157 [00:09<00:27,  4.27it/s]
```

```text
batch accuracy 0.80259:  25%|██▌       | 40/157 [00:09<00:27,  4.27it/s]
```

```text
batch accuracy 0.80259:  26%|██▌       | 41/157 [00:09<00:27,  4.28it/s]
```

```text
batch accuracy 0.80357:  26%|██▌       | 41/157 [00:09<00:27,  4.28it/s]
```

```text
batch accuracy 0.80357:  27%|██▋       | 42/157 [00:09<00:26,  4.29it/s]
```

```text
batch accuracy 0.80414:  27%|██▋       | 42/157 [00:10<00:26,  4.29it/s]
```

```text
batch accuracy 0.80414:  27%|██▋       | 43/157 [00:10<00:26,  4.30it/s]
```

```text
batch accuracy 0.80291:  27%|██▋       | 43/157 [00:10<00:26,  4.30it/s]
```

```text
batch accuracy 0.80291:  28%|██▊       | 44/157 [00:10<00:26,  4.31it/s]
```

```text
batch accuracy 0.80243:  28%|██▊       | 44/157 [00:10<00:26,  4.31it/s]
```

```text
batch accuracy 0.80243:  29%|██▊       | 45/157 [00:10<00:25,  4.32it/s]
```

```text
batch accuracy 0.80163:  29%|██▊       | 45/157 [00:10<00:25,  4.32it/s]
```

```text
batch accuracy 0.80163:  29%|██▉       | 46/157 [00:10<00:25,  4.32it/s]
```

```text
batch accuracy 0.80153:  29%|██▉       | 46/157 [00:10<00:25,  4.32it/s]
```

```text
batch accuracy 0.80153:  30%|██▉       | 47/157 [00:10<00:25,  4.33it/s]
```

```text
batch accuracy 0.80111:  30%|██▉       | 47/157 [00:11<00:25,  4.33it/s]
```

```text
batch accuracy 0.80111:  31%|███       | 48/157 [00:11<00:25,  4.34it/s]
```

```text
batch accuracy 0.80325:  31%|███       | 48/157 [00:11<00:25,  4.34it/s]
```

```text
batch accuracy 0.80325:  31%|███       | 49/157 [00:11<00:24,  4.35it/s]
```

```text
batch accuracy 0.80312:  31%|███       | 49/157 [00:11<00:24,  4.35it/s]
```

```text
batch accuracy 0.80312:  32%|███▏      | 50/157 [00:11<00:24,  4.36it/s]
```

```text
batch accuracy 0.80239:  32%|███▏      | 50/157 [00:11<00:24,  4.36it/s]
```

```text
batch accuracy 0.80239:  32%|███▏      | 51/157 [00:11<00:24,  4.36it/s]
```

```text
batch accuracy 0.80228:  32%|███▏      | 51/157 [00:12<00:24,  4.36it/s]
```

```text
batch accuracy 0.80228:  33%|███▎      | 52/157 [00:12<00:24,  4.37it/s]
```

```text
batch accuracy 0.80395:  33%|███▎      | 52/157 [00:12<00:24,  4.37it/s]
```

```text
batch accuracy 0.80395:  34%|███▍      | 53/157 [00:12<00:23,  4.37it/s]
```

```text
batch accuracy 0.80440:  34%|███▍      | 53/157 [00:12<00:23,  4.37it/s]
```

```text
batch accuracy 0.80440:  34%|███▍      | 54/157 [00:12<00:23,  4.39it/s]
```

```text
batch accuracy 0.80426:  34%|███▍      | 54/157 [00:12<00:23,  4.39it/s]
```

```text
batch accuracy 0.80426:  35%|███▌      | 55/157 [00:12<00:23,  4.39it/s]
```

```text
batch accuracy 0.80441:  35%|███▌      | 55/157 [00:13<00:23,  4.39it/s]
```

```text
batch accuracy 0.80441:  36%|███▌      | 56/157 [00:13<00:23,  4.38it/s]
```

```text
batch accuracy 0.80428:  36%|███▌      | 56/157 [00:13<00:23,  4.38it/s]
```

```text
batch accuracy 0.80428:  36%|███▋      | 57/157 [00:13<00:22,  4.38it/s]
```

```text
batch accuracy 0.80415:  36%|███▋      | 57/157 [00:13<00:22,  4.38it/s]
```

```text
batch accuracy 0.80415:  37%|███▋      | 58/157 [00:13<00:22,  4.39it/s]
```

```text
batch accuracy 0.80429:  37%|███▋      | 58/157 [00:13<00:22,  4.39it/s]
```

```text
batch accuracy 0.80429:  38%|███▊      | 59/157 [00:13<00:22,  4.40it/s]
```

```text
batch accuracy 0.80312:  38%|███▊      | 59/157 [00:13<00:22,  4.40it/s]
```

```text
batch accuracy 0.80312:  38%|███▊      | 60/157 [00:13<00:22,  4.40it/s]
```

```text
batch accuracy 0.80405:  38%|███▊      | 60/157 [00:14<00:22,  4.40it/s]
```

```text
batch accuracy 0.80405:  39%|███▉      | 61/157 [00:14<00:21,  4.40it/s]
```

```text
batch accuracy 0.80469:  39%|███▉      | 61/157 [00:14<00:21,  4.40it/s]
```

```text
batch accuracy 0.80469:  39%|███▉      | 62/157 [00:14<00:21,  4.40it/s]
```

```text
batch accuracy 0.80481:  39%|███▉      | 62/157 [00:14<00:21,  4.40it/s]
```

```text
batch accuracy 0.80481:  40%|████      | 63/157 [00:14<00:21,  4.40it/s]
```

```text
batch accuracy 0.80518:  40%|████      | 63/157 [00:14<00:21,  4.40it/s]
```

```text
batch accuracy 0.80518:  41%|████      | 64/157 [00:14<00:21,  4.40it/s]
```

```text
batch accuracy 0.80577:  41%|████      | 64/157 [00:15<00:21,  4.40it/s]
```

```text
batch accuracy 0.80577:  41%|████▏     | 65/157 [00:15<00:20,  4.39it/s]
```

```text
batch accuracy 0.80587:  41%|████▏     | 65/157 [00:15<00:20,  4.39it/s]
```

```text
batch accuracy 0.80587:  42%|████▏     | 66/157 [00:15<00:20,  4.40it/s]
```

```text
batch accuracy 0.80620:  42%|████▏     | 66/157 [00:15<00:20,  4.40it/s]
```

```text
batch accuracy 0.80620:  43%|████▎     | 67/157 [00:15<00:20,  4.39it/s]
```

```text
batch accuracy 0.80630:  43%|████▎     | 67/157 [00:15<00:20,  4.39it/s]
```

```text
batch accuracy 0.80630:  43%|████▎     | 68/157 [00:15<00:20,  4.40it/s]
```

```text
batch accuracy 0.80707:  43%|████▎     | 68/157 [00:16<00:20,  4.40it/s]
```

```text
batch accuracy 0.80707:  44%|████▍     | 69/157 [00:16<00:20,  4.40it/s]
```

```text
batch accuracy 0.80848:  44%|████▍     | 69/157 [00:16<00:20,  4.40it/s]
```

```text
batch accuracy 0.80848:  45%|████▍     | 70/157 [00:16<00:19,  4.39it/s]
```

```text
batch accuracy 0.80832:  45%|████▍     | 70/157 [00:16<00:19,  4.39it/s]
```

```text
batch accuracy 0.80832:  45%|████▌     | 71/157 [00:16<00:19,  4.38it/s]
```

```text
batch accuracy 0.80664:  45%|████▌     | 71/157 [00:16<00:19,  4.38it/s]
```

```text
batch accuracy 0.80664:  46%|████▌     | 72/157 [00:16<00:19,  4.39it/s]
```

```text
batch accuracy 0.80693:  46%|████▌     | 72/157 [00:16<00:19,  4.39it/s]
```

```text
batch accuracy 0.80693:  46%|████▋     | 73/157 [00:16<00:19,  4.39it/s]
```

```text
batch accuracy 0.80743:  46%|████▋     | 73/157 [00:17<00:19,  4.39it/s]
```

```text
batch accuracy 0.80743:  47%|████▋     | 74/157 [00:17<00:18,  4.38it/s]
```

```text
batch accuracy 0.80688:  47%|████▋     | 74/157 [00:17<00:18,  4.38it/s]
```

```text
batch accuracy 0.80688:  48%|████▊     | 75/157 [00:17<00:18,  4.39it/s]
```

```text
batch accuracy 0.80736:  48%|████▊     | 75/157 [00:17<00:18,  4.39it/s]
```

```text
batch accuracy 0.80736:  48%|████▊     | 76/157 [00:17<00:18,  4.39it/s]
```

```text
batch accuracy 0.80702:  48%|████▊     | 76/157 [00:17<00:18,  4.39it/s]
```

```text
batch accuracy 0.80702:  49%|████▉     | 77/157 [00:17<00:18,  4.39it/s]
```

```text
batch accuracy 0.80689:  49%|████▉     | 77/157 [00:18<00:18,  4.39it/s]
```

```text
batch accuracy 0.80689:  50%|████▉     | 78/157 [00:18<00:18,  4.38it/s]
```

```text
batch accuracy 0.80736:  50%|████▉     | 78/157 [00:18<00:18,  4.38it/s]
```

```text
batch accuracy 0.80736:  50%|█████     | 79/157 [00:18<00:17,  4.38it/s]
```

```text
batch accuracy 0.80684:  50%|█████     | 79/157 [00:18<00:17,  4.38it/s]
```

```text
batch accuracy 0.80684:  51%|█████     | 80/157 [00:18<00:17,  4.38it/s]
```

```text
batch accuracy 0.80748:  51%|█████     | 80/157 [00:18<00:17,  4.38it/s]
```

```text
batch accuracy 0.80748:  52%|█████▏    | 81/157 [00:18<00:17,  4.39it/s]
```

```text
batch accuracy 0.80812:  52%|█████▏    | 81/157 [00:18<00:17,  4.39it/s]
```

```text
batch accuracy 0.80812:  52%|█████▏    | 82/157 [00:18<00:17,  4.39it/s]
```

```text
batch accuracy 0.80761:  52%|█████▏    | 82/157 [00:19<00:17,  4.39it/s]
```

```text
batch accuracy 0.80761:  53%|█████▎    | 83/157 [00:19<00:16,  4.39it/s]
```

```text
batch accuracy 0.80785:  53%|█████▎    | 83/157 [00:19<00:16,  4.39it/s]
```

```text
batch accuracy 0.80785:  54%|█████▎    | 84/157 [00:19<00:16,  4.39it/s]
```

```text
batch accuracy 0.80735:  54%|█████▎    | 84/157 [00:19<00:16,  4.39it/s]
```

```text
batch accuracy 0.80735:  54%|█████▍    | 85/157 [00:19<00:16,  4.39it/s]
```

```text
batch accuracy 0.80759:  54%|█████▍    | 85/157 [00:19<00:16,  4.39it/s]
```

```text
batch accuracy 0.80759:  55%|█████▍    | 86/157 [00:19<00:16,  4.39it/s]
```

```text
batch accuracy 0.80675:  55%|█████▍    | 86/157 [00:20<00:16,  4.39it/s]
```

```text
batch accuracy 0.80675:  55%|█████▌    | 87/157 [00:20<00:15,  4.39it/s]
```

```text
batch accuracy 0.80593:  55%|█████▌    | 87/157 [00:20<00:15,  4.39it/s]
```

```text
batch accuracy 0.80593:  56%|█████▌    | 88/157 [00:20<00:15,  4.39it/s]
```

```text
batch accuracy 0.80513:  56%|█████▌    | 88/157 [00:20<00:15,  4.39it/s]
```

```text
batch accuracy 0.80513:  57%|█████▋    | 89/157 [00:20<00:15,  4.40it/s]
```

```text
batch accuracy 0.80556:  57%|█████▋    | 89/157 [00:20<00:15,  4.40it/s]
```

```text
batch accuracy 0.80556:  57%|█████▋    | 90/157 [00:20<00:15,  4.39it/s]
```

```text
batch accuracy 0.80495:  57%|█████▋    | 90/157 [00:21<00:15,  4.39it/s]
```

```text
batch accuracy 0.80495:  58%|█████▊    | 91/157 [00:21<00:15,  4.28it/s]
```

```text
batch accuracy 0.80435:  58%|█████▊    | 91/157 [00:21<00:15,  4.28it/s]
```

```text
batch accuracy 0.80435:  59%|█████▊    | 92/157 [00:21<00:15,  4.17it/s]
```

```text
batch accuracy 0.80427:  59%|█████▊    | 92/157 [00:21<00:15,  4.17it/s]
```

```text
batch accuracy 0.80427:  59%|█████▉    | 93/157 [00:21<00:15,  4.18it/s]
```

```text
batch accuracy 0.80469:  59%|█████▉    | 93/157 [00:21<00:15,  4.18it/s]
```

```text
batch accuracy 0.80469:  60%|█████▉    | 94/157 [00:21<00:14,  4.21it/s]
```

```text
batch accuracy 0.80493:  60%|█████▉    | 94/157 [00:21<00:14,  4.21it/s]
```

```text
batch accuracy 0.80493:  61%|██████    | 95/157 [00:21<00:14,  4.24it/s]
```

```text
batch accuracy 0.80583:  61%|██████    | 95/157 [00:22<00:14,  4.24it/s]
```

```text
batch accuracy 0.80583:  61%|██████    | 96/157 [00:22<00:14,  4.26it/s]
```

```text
batch accuracy 0.80654:  61%|██████    | 96/157 [00:22<00:14,  4.26it/s]
```

```text
batch accuracy 0.80654:  62%|██████▏   | 97/157 [00:22<00:14,  4.27it/s]
```

```text
batch accuracy 0.80660:  62%|██████▏   | 97/157 [00:22<00:14,  4.27it/s]
```

```text
batch accuracy 0.80660:  62%|██████▏   | 98/157 [00:22<00:13,  4.27it/s]
```

```text
batch accuracy 0.80713:  62%|██████▏   | 98/157 [00:22<00:13,  4.27it/s]
```

```text
batch accuracy 0.80713:  63%|██████▎   | 99/157 [00:22<00:13,  4.26it/s]
```

```text
batch accuracy 0.80688:  63%|██████▎   | 99/157 [00:23<00:13,  4.26it/s]
```

```text
batch accuracy 0.80688:  64%|██████▎   | 100/157 [00:23<00:13,  4.26it/s]
```

```text
batch accuracy 0.80647:  64%|██████▎   | 100/157 [00:23<00:13,  4.26it/s]
```

```text
batch accuracy 0.80647:  64%|██████▍   | 101/157 [00:23<00:13,  4.26it/s]
```

```text
batch accuracy 0.80668:  64%|██████▍   | 101/157 [00:23<00:13,  4.26it/s]
```

```text
batch accuracy 0.80668:  65%|██████▍   | 102/157 [00:23<00:12,  4.26it/s]
```

```text
batch accuracy 0.80658:  65%|██████▍   | 102/157 [00:23<00:12,  4.26it/s]
```

```text
batch accuracy 0.80658:  66%|██████▌   | 103/157 [00:23<00:12,  4.27it/s]
```

```text
batch accuracy 0.80649:  66%|██████▌   | 103/157 [00:24<00:12,  4.27it/s]
```

```text
batch accuracy 0.80649:  66%|██████▌   | 104/157 [00:24<00:12,  4.28it/s]
```

```text
batch accuracy 0.80625:  66%|██████▌   | 104/157 [00:24<00:12,  4.28it/s]
```

```text
batch accuracy 0.80625:  67%|██████▋   | 105/157 [00:24<00:12,  4.29it/s]
```

```text
batch accuracy 0.80616:  67%|██████▋   | 105/157 [00:24<00:12,  4.29it/s]
```

```text
batch accuracy 0.80616:  68%|██████▊   | 106/157 [00:24<00:11,  4.29it/s]
```

```text
batch accuracy 0.80593:  68%|██████▊   | 106/157 [00:24<00:11,  4.29it/s]
```

```text
batch accuracy 0.80593:  68%|██████▊   | 107/157 [00:24<00:11,  4.30it/s]
```

```text
batch accuracy 0.80686:  68%|██████▊   | 107/157 [00:25<00:11,  4.30it/s]
```

```text
batch accuracy 0.80686:  69%|██████▉   | 108/157 [00:25<00:11,  4.30it/s]
```

```text
batch accuracy 0.80734:  69%|██████▉   | 108/157 [00:25<00:11,  4.30it/s]
```

```text
batch accuracy 0.80734:  69%|██████▉   | 109/157 [00:25<00:11,  4.30it/s]
```

```text
batch accuracy 0.80696:  69%|██████▉   | 109/157 [00:25<00:11,  4.30it/s]
```

```text
batch accuracy 0.80696:  70%|███████   | 110/157 [00:25<00:10,  4.30it/s]
```

```text
batch accuracy 0.80659:  70%|███████   | 110/157 [00:25<00:10,  4.30it/s]
```

```text
batch accuracy 0.80659:  71%|███████   | 111/157 [00:25<00:10,  4.31it/s]
```

```text
batch accuracy 0.80692:  71%|███████   | 111/157 [00:25<00:10,  4.31it/s]
```

```text
batch accuracy 0.80692:  71%|███████▏  | 112/157 [00:25<00:10,  4.32it/s]
```

```text
batch accuracy 0.80711:  71%|███████▏  | 112/157 [00:26<00:10,  4.32it/s]
```

```text
batch accuracy 0.80711:  72%|███████▏  | 113/157 [00:26<00:10,  4.32it/s]
```

```text
batch accuracy 0.80798:  72%|███████▏  | 113/157 [00:26<00:10,  4.32it/s]
```

```text
batch accuracy 0.80798:  73%|███████▎  | 114/157 [00:26<00:09,  4.33it/s]
```

```text
batch accuracy 0.80870:  73%|███████▎  | 114/157 [00:26<00:09,  4.33it/s]
```

```text
batch accuracy 0.80870:  73%|███████▎  | 115/157 [00:26<00:10,  4.19it/s]
```

```text
batch accuracy 0.80859:  73%|███████▎  | 115/157 [00:26<00:10,  4.19it/s]
```

```text
batch accuracy 0.80859:  74%|███████▍  | 116/157 [00:26<00:09,  4.16it/s]
```

```text
batch accuracy 0.80783:  74%|███████▍  | 116/157 [00:27<00:09,  4.16it/s]
```

```text
batch accuracy 0.80783:  75%|███████▍  | 117/157 [00:27<00:09,  4.20it/s]
```

```text
batch accuracy 0.80787:  75%|███████▍  | 117/157 [00:27<00:09,  4.20it/s]
```

```text
batch accuracy 0.80787:  75%|███████▌  | 118/157 [00:27<00:09,  4.22it/s]
```

```text
batch accuracy 0.80712:  75%|███████▌  | 118/157 [00:27<00:09,  4.22it/s]
```

```text
batch accuracy 0.80712:  76%|███████▌  | 119/157 [00:27<00:09,  4.22it/s]
```

```text
batch accuracy 0.80729:  76%|███████▌  | 119/157 [00:27<00:09,  4.22it/s]
```

```text
batch accuracy 0.80729:  76%|███████▋  | 120/157 [00:27<00:08,  4.22it/s]
```

```text
batch accuracy 0.80733:  76%|███████▋  | 120/157 [00:28<00:08,  4.22it/s]
```

```text
batch accuracy 0.80733:  77%|███████▋  | 121/157 [00:28<00:08,  4.11it/s]
```

```text
batch accuracy 0.80712:  77%|███████▋  | 121/157 [00:28<00:08,  4.11it/s]
```

```text
batch accuracy 0.80712:  78%|███████▊  | 122/157 [00:28<00:08,  4.05it/s]
```

```text
batch accuracy 0.80678:  78%|███████▊  | 122/157 [00:28<00:08,  4.05it/s]
```

```text
batch accuracy 0.80678:  78%|███████▊  | 123/157 [00:28<00:08,  4.09it/s]
```

```text
batch accuracy 0.80607:  78%|███████▊  | 123/157 [00:28<00:08,  4.09it/s]
```

```text
batch accuracy 0.80607:  79%|███████▉  | 124/157 [00:28<00:08,  4.11it/s]
```

```text
batch accuracy 0.80650:  79%|███████▉  | 124/157 [00:29<00:08,  4.11it/s]
```

```text
batch accuracy 0.80650:  80%|███████▉  | 125/157 [00:29<00:07,  4.13it/s]
```

```text
batch accuracy 0.80655:  80%|███████▉  | 125/157 [00:29<00:07,  4.13it/s]
```

```text
batch accuracy 0.80655:  80%|████████  | 126/157 [00:29<00:07,  4.13it/s]
```

```text
batch accuracy 0.80672:  80%|████████  | 126/157 [00:29<00:07,  4.13it/s]
```

```text
batch accuracy 0.80672:  81%|████████  | 127/157 [00:29<00:07,  4.13it/s]
```

```text
batch accuracy 0.80701:  81%|████████  | 127/157 [00:29<00:07,  4.13it/s]
```

```text
batch accuracy 0.80701:  82%|████████▏ | 128/157 [00:29<00:07,  4.13it/s]
```

```text
batch accuracy 0.80656:  82%|████████▏ | 128/157 [00:30<00:07,  4.13it/s]
```

```text
batch accuracy 0.80656:  82%|████████▏ | 129/157 [00:30<00:06,  4.13it/s]
```

```text
batch accuracy 0.80661:  82%|████████▏ | 129/157 [00:30<00:06,  4.13it/s]
```

```text
batch accuracy 0.80661:  83%|████████▎ | 130/157 [00:30<00:06,  4.01it/s]
```

```text
batch accuracy 0.80701:  83%|████████▎ | 130/157 [00:30<00:06,  4.01it/s]
```

```text
batch accuracy 0.80701:  83%|████████▎ | 131/157 [00:30<00:06,  3.93it/s]
```

```text
batch accuracy 0.80658:  83%|████████▎ | 131/157 [00:30<00:06,  3.93it/s]
```

```text
batch accuracy 0.80658:  84%|████████▍ | 132/157 [00:30<00:06,  3.95it/s]
```

```text
batch accuracy 0.80616:  84%|████████▍ | 132/157 [00:31<00:06,  3.95it/s]
```

```text
batch accuracy 0.80616:  85%|████████▍ | 133/157 [00:31<00:06,  3.97it/s]
```

```text
batch accuracy 0.80597:  85%|████████▍ | 133/157 [00:31<00:06,  3.97it/s]
```

```text
batch accuracy 0.80597:  85%|████████▌ | 134/157 [00:31<00:05,  4.00it/s]
```

```text
batch accuracy 0.80521:  85%|████████▌ | 134/157 [00:31<00:05,  4.00it/s]
```

```text
batch accuracy 0.80521:  86%|████████▌ | 135/157 [00:31<00:05,  4.02it/s]
```

```text
batch accuracy 0.80561:  86%|████████▌ | 135/157 [00:31<00:05,  4.02it/s]
```

```text
batch accuracy 0.80561:  87%|████████▋ | 136/157 [00:31<00:05,  3.99it/s]
```

```text
batch accuracy 0.80543:  87%|████████▋ | 136/157 [00:32<00:05,  3.99it/s]
```

```text
batch accuracy 0.80543:  87%|████████▋ | 137/157 [00:32<00:05,  3.94it/s]
```

```text
batch accuracy 0.80593:  87%|████████▋ | 137/157 [00:32<00:05,  3.94it/s]
```

```text
batch accuracy 0.80593:  88%|████████▊ | 138/157 [00:32<00:04,  3.90it/s]
```

```text
batch accuracy 0.80632:  88%|████████▊ | 138/157 [00:32<00:04,  3.90it/s]
```

```text
batch accuracy 0.80632:  89%|████████▊ | 139/157 [00:32<00:04,  3.89it/s]
```

```text
batch accuracy 0.80569:  89%|████████▊ | 139/157 [00:32<00:04,  3.89it/s]
```

```text
batch accuracy 0.80569:  89%|████████▉ | 140/157 [00:32<00:04,  3.89it/s]
```

```text
batch accuracy 0.80607:  89%|████████▉ | 140/157 [00:33<00:04,  3.89it/s]
```

```text
batch accuracy 0.80607:  90%|████████▉ | 141/157 [00:33<00:04,  3.87it/s]
```

```text
batch accuracy 0.80590:  90%|████████▉ | 141/157 [00:33<00:04,  3.87it/s]
```

```text
batch accuracy 0.80590:  90%|█████████ | 142/157 [00:33<00:03,  3.87it/s]
```

```text
batch accuracy 0.80573:  90%|█████████ | 142/157 [00:33<00:03,  3.87it/s]
```

```text
batch accuracy 0.80573:  91%|█████████ | 143/157 [00:33<00:03,  3.86it/s]
```

```text
batch accuracy 0.80577:  91%|█████████ | 143/157 [00:33<00:03,  3.86it/s]
```

```text
batch accuracy 0.80577:  92%|█████████▏| 144/157 [00:33<00:03,  3.84it/s]
```

```text
batch accuracy 0.80647:  92%|█████████▏| 144/157 [00:34<00:03,  3.84it/s]
```

```text
batch accuracy 0.80647:  92%|█████████▏| 145/157 [00:34<00:03,  3.83it/s]
```

```text
batch accuracy 0.80672:  92%|█████████▏| 145/157 [00:34<00:03,  3.83it/s]
```

```text
batch accuracy 0.80672:  93%|█████████▎| 146/157 [00:34<00:02,  3.82it/s]
```

```text
batch accuracy 0.80708:  93%|█████████▎| 146/157 [00:34<00:02,  3.82it/s]
```

```text
batch accuracy 0.80708:  94%|█████████▎| 147/157 [00:34<00:02,  3.82it/s]
```

```text
batch accuracy 0.80712:  94%|█████████▎| 147/157 [00:34<00:02,  3.82it/s]
```

```text
batch accuracy 0.80712:  94%|█████████▍| 148/157 [00:34<00:02,  3.83it/s]
```

```text
batch accuracy 0.80736:  94%|█████████▍| 148/157 [00:35<00:02,  3.83it/s]
```

```text
batch accuracy 0.80736:  95%|█████████▍| 149/157 [00:35<00:02,  3.69it/s]
```

```text
batch accuracy 0.80802:  95%|█████████▍| 149/157 [00:35<00:02,  3.69it/s]
```

```text
batch accuracy 0.80802:  96%|█████████▌| 150/157 [00:35<00:01,  3.67it/s]
```

```text
batch accuracy 0.80815:  96%|█████████▌| 150/157 [00:35<00:01,  3.67it/s]
```

```text
batch accuracy 0.80815:  96%|█████████▌| 151/157 [00:35<00:01,  3.60it/s]
```

```text
batch accuracy 0.80829:  96%|█████████▌| 151/157 [00:36<00:01,  3.60it/s]
```

```text
batch accuracy 0.80829:  97%|█████████▋| 152/157 [00:36<00:01,  3.56it/s]
```

```text
batch accuracy 0.80801:  97%|█████████▋| 152/157 [00:36<00:01,  3.56it/s]
```

```text
batch accuracy 0.80801:  97%|█████████▋| 153/157 [00:36<00:01,  3.63it/s]
```

```text
batch accuracy 0.80793:  97%|█████████▋| 153/157 [00:36<00:01,  3.63it/s]
```

```text
batch accuracy 0.80793:  98%|█████████▊| 154/157 [00:36<00:00,  3.68it/s]
```

```text
batch accuracy 0.80776:  98%|█████████▊| 154/157 [00:36<00:00,  3.68it/s]
```

```text
batch accuracy 0.80776:  99%|█████████▊| 155/157 [00:36<00:00,  3.60it/s]
```

```text
batch accuracy 0.80789:  99%|█████████▊| 155/157 [00:37<00:00,  3.60it/s]
```

```text
batch accuracy 0.80789:  99%|█████████▉| 156/157 [00:37<00:00,  3.52it/s]
```

```text
batch accuracy 0.80790:  99%|█████████▉| 156/157 [00:37<00:00,  3.52it/s]
```

```text
batch accuracy 0.80790: 100%|██████████| 157/157 [00:37<00:00,  4.21it/s]
```

```text
Эпоха 2: val top-1 = 0.8079
```


## Ячейка 15

```python
epoch = 3
avg_loss, train_acc, secs = train_one_epoch(epoch)
print(f"Эпоха {epoch}: loss {avg_loss:.4f} | train acc {train_acc:.4f} | {secs:.0f} с")
val_acc = ImageNetEvaluate(val_loader, net, DEVICE).evaluate()
print(f"Эпоха {epoch}: val top-1 = {val_acc:.4f}")
history.append({"epoch": epoch, "loss": avg_loss, "train_acc": train_acc,
                "val_acc": val_acc, "seconds": secs})
save_checkpoint(epoch)
```

```text
эпоха 3 шаг 0/3125 loss 1.4820 acc 0.9688 прошло 0 с
```

```text
эпоха 3 шаг 500/3125 loss 1.5230 acc 0.8269 прошло 141 с
```

```text
эпоха 3 шаг 1000/3125 loss 1.5152 acc 0.8303 прошло 284 с
```

```text
эпоха 3 шаг 1500/3125 loss 1.5115 acc 0.8310 прошло 428 с
```

```text
эпоха 3 шаг 2000/3125 loss 1.5060 acc 0.8333 прошло 570 с
```

```text
эпоха 3 шаг 2500/3125 loss 1.5021 acc 0.8344 прошло 719 с
```

```text
эпоха 3 шаг 3000/3125 loss 1.5011 acc 0.8344 прошло 855 с
```

```text
Эпоха 3: loss 1.4994 | train acc 0.8347 | 890 с
```

```text
  0%|          | 0/157 [00:00<?, ?it/s]
```

```text
batch accuracy 0.85938:   0%|          | 0/157 [00:00<?, ?it/s]
```

```text
batch accuracy 0.85938:   1%|          | 1/157 [00:00<00:36,  4.29it/s]
```

```text
batch accuracy 0.86719:   1%|          | 1/157 [00:00<00:36,  4.29it/s]
```

```text
batch accuracy 0.86719:   1%|▏         | 2/157 [00:00<00:36,  4.29it/s]
```

```text
batch accuracy 0.85417:   1%|▏         | 2/157 [00:00<00:36,  4.29it/s]
```

```text
batch accuracy 0.85417:   2%|▏         | 3/157 [00:00<00:36,  4.27it/s]
```

```text
batch accuracy 0.82031:   2%|▏         | 3/157 [00:00<00:36,  4.27it/s]
```

```text
batch accuracy 0.82031:   3%|▎         | 4/157 [00:00<00:35,  4.26it/s]
```

```text
batch accuracy 0.83125:   3%|▎         | 4/157 [00:01<00:35,  4.26it/s]
```

```text
batch accuracy 0.83125:   3%|▎         | 5/157 [00:01<00:35,  4.26it/s]
```

```text
batch accuracy 0.83073:   3%|▎         | 5/157 [00:01<00:35,  4.26it/s]
```

```text
batch accuracy 0.83073:   4%|▍         | 6/157 [00:01<00:35,  4.26it/s]
```

```text
batch accuracy 0.82366:   4%|▍         | 6/157 [00:01<00:35,  4.26it/s]
```

```text
batch accuracy 0.82366:   4%|▍         | 7/157 [00:01<00:35,  4.25it/s]
```

```text
batch accuracy 0.82812:   4%|▍         | 7/157 [00:01<00:35,  4.25it/s]
```

```text
batch accuracy 0.82812:   5%|▌         | 8/157 [00:01<00:35,  4.24it/s]
```

```text
batch accuracy 0.81944:   5%|▌         | 8/157 [00:02<00:35,  4.24it/s]
```

```text
batch accuracy 0.81944:   6%|▌         | 9/157 [00:02<00:35,  4.22it/s]
```

```text
batch accuracy 0.81563:   6%|▌         | 9/157 [00:02<00:35,  4.22it/s]
```

```text
batch accuracy 0.81563:   6%|▋         | 10/157 [00:02<00:34,  4.20it/s]
```

```text
batch accuracy 0.81392:   6%|▋         | 10/157 [00:02<00:34,  4.20it/s]
```

```text
batch accuracy 0.81392:   7%|▋         | 11/157 [00:02<00:34,  4.20it/s]
```

```text
batch accuracy 0.81771:   7%|▋         | 11/157 [00:02<00:34,  4.20it/s]
```

```text
batch accuracy 0.81771:   8%|▊         | 12/157 [00:02<00:34,  4.19it/s]
```

```text
batch accuracy 0.82091:   8%|▊         | 12/157 [00:03<00:34,  4.19it/s]
```

```text
batch accuracy 0.82091:   8%|▊         | 13/157 [00:03<00:34,  4.19it/s]
```

```text
batch accuracy 0.82031:   8%|▊         | 13/157 [00:03<00:34,  4.19it/s]
```

```text
batch accuracy 0.82031:   9%|▉         | 14/157 [00:03<00:34,  4.18it/s]
```

```text
batch accuracy 0.81875:   9%|▉         | 14/157 [00:03<00:34,  4.18it/s]
```

```text
batch accuracy 0.81875:  10%|▉         | 15/157 [00:03<00:33,  4.18it/s]
```

```text
batch accuracy 0.82129:  10%|▉         | 15/157 [00:03<00:33,  4.18it/s]
```

```text
batch accuracy 0.82129:  10%|█         | 16/157 [00:03<00:33,  4.18it/s]
```

```text
batch accuracy 0.81893:  10%|█         | 16/157 [00:04<00:33,  4.18it/s]
```

```text
batch accuracy 0.81893:  11%|█         | 17/157 [00:04<00:33,  4.18it/s]
```

```text
batch accuracy 0.81771:  11%|█         | 17/157 [00:04<00:33,  4.18it/s]
```

```text
batch accuracy 0.81771:  11%|█▏        | 18/157 [00:04<00:33,  4.17it/s]
```

```text
batch accuracy 0.81826:  11%|█▏        | 18/157 [00:04<00:33,  4.17it/s]
```

```text
batch accuracy 0.81826:  12%|█▏        | 19/157 [00:04<00:33,  4.16it/s]
```

```text
batch accuracy 0.81406:  12%|█▏        | 19/157 [00:04<00:33,  4.16it/s]
```

```text
batch accuracy 0.81406:  13%|█▎        | 20/157 [00:04<00:32,  4.17it/s]
```

```text
batch accuracy 0.81473:  13%|█▎        | 20/157 [00:04<00:32,  4.17it/s]
```

```text
batch accuracy 0.81473:  13%|█▎        | 21/157 [00:04<00:32,  4.16it/s]
```

```text
batch accuracy 0.80824:  13%|█▎        | 21/157 [00:05<00:32,  4.16it/s]
```

```text
batch accuracy 0.80824:  14%|█▍        | 22/157 [00:05<00:32,  4.16it/s]
```

```text
batch accuracy 0.80774:  14%|█▍        | 22/157 [00:05<00:32,  4.16it/s]
```

```text
batch accuracy 0.80774:  15%|█▍        | 23/157 [00:05<00:32,  4.16it/s]
```

```text
batch accuracy 0.80729:  15%|█▍        | 23/157 [00:05<00:32,  4.16it/s]
```

```text
batch accuracy 0.80729:  15%|█▌        | 24/157 [00:05<00:31,  4.16it/s]
```

```text
batch accuracy 0.80812:  15%|█▌        | 24/157 [00:05<00:31,  4.16it/s]
```

```text
batch accuracy 0.80812:  16%|█▌        | 25/157 [00:05<00:31,  4.16it/s]
```

```text
batch accuracy 0.80709:  16%|█▌        | 25/157 [00:06<00:31,  4.16it/s]
```

```text
batch accuracy 0.80709:  17%|█▋        | 26/157 [00:06<00:31,  4.17it/s]
```

```text
batch accuracy 0.80961:  17%|█▋        | 26/157 [00:06<00:31,  4.17it/s]
```

```text
batch accuracy 0.80961:  17%|█▋        | 27/157 [00:06<00:31,  4.17it/s]
```

```text
batch accuracy 0.81250:  17%|█▋        | 27/157 [00:06<00:31,  4.17it/s]
```

```text
batch accuracy 0.81250:  18%|█▊        | 28/157 [00:06<00:30,  4.17it/s]
```

```text
batch accuracy 0.81304:  18%|█▊        | 28/157 [00:06<00:30,  4.17it/s]
```

```text
batch accuracy 0.81304:  18%|█▊        | 29/157 [00:06<00:30,  4.17it/s]
```

```text
batch accuracy 0.81354:  18%|█▊        | 29/157 [00:07<00:30,  4.17it/s]
```

```text
batch accuracy 0.81354:  19%|█▉        | 30/157 [00:07<00:30,  4.18it/s]
```

```text
batch accuracy 0.81351:  19%|█▉        | 30/157 [00:07<00:30,  4.18it/s]
```

```text
batch accuracy 0.81351:  20%|█▉        | 31/157 [00:07<00:30,  4.17it/s]
```

```text
batch accuracy 0.81348:  20%|█▉        | 31/157 [00:07<00:30,  4.17it/s]
```

```text
batch accuracy 0.81348:  20%|██        | 32/157 [00:07<00:29,  4.17it/s]
```

```text
batch accuracy 0.81108:  20%|██        | 32/157 [00:07<00:29,  4.17it/s]
```

```text
batch accuracy 0.81108:  21%|██        | 33/157 [00:07<00:29,  4.17it/s]
```

```text
batch accuracy 0.81250:  21%|██        | 33/157 [00:08<00:29,  4.17it/s]
```

```text
batch accuracy 0.81250:  22%|██▏       | 34/157 [00:08<00:29,  4.17it/s]
```

```text
batch accuracy 0.81295:  22%|██▏       | 34/157 [00:08<00:29,  4.17it/s]
```

```text
batch accuracy 0.81295:  22%|██▏       | 35/157 [00:08<00:29,  4.17it/s]
```

```text
batch accuracy 0.81554:  22%|██▏       | 35/157 [00:08<00:29,  4.17it/s]
```

```text
batch accuracy 0.81554:  23%|██▎       | 36/157 [00:08<00:29,  4.16it/s]
```

```text
batch accuracy 0.81377:  23%|██▎       | 36/157 [00:08<00:29,  4.16it/s]
```

```text
batch accuracy 0.81377:  24%|██▎       | 37/157 [00:08<00:28,  4.16it/s]
```

```text
batch accuracy 0.81332:  24%|██▎       | 37/157 [00:09<00:28,  4.16it/s]
```

```text
batch accuracy 0.81332:  24%|██▍       | 38/157 [00:09<00:28,  4.14it/s]
```

```text
batch accuracy 0.81330:  24%|██▍       | 38/157 [00:09<00:28,  4.14it/s]
```

```text
batch accuracy 0.81330:  25%|██▍       | 39/157 [00:09<00:28,  4.14it/s]
```

```text
batch accuracy 0.81289:  25%|██▍       | 39/157 [00:09<00:28,  4.14it/s]
```

```text
batch accuracy 0.81289:  25%|██▌       | 40/157 [00:09<00:28,  4.13it/s]
```

```text
batch accuracy 0.81364:  25%|██▌       | 40/157 [00:09<00:28,  4.13it/s]
```

```text
batch accuracy 0.81364:  26%|██▌       | 41/157 [00:09<00:28,  4.12it/s]
```

```text
batch accuracy 0.81399:  26%|██▌       | 41/157 [00:10<00:28,  4.12it/s]
```

```text
batch accuracy 0.81399:  27%|██▋       | 42/157 [00:10<00:28,  4.10it/s]
```

```text
batch accuracy 0.81504:  27%|██▋       | 42/157 [00:10<00:28,  4.10it/s]
```

```text
batch accuracy 0.81504:  27%|██▋       | 43/157 [00:10<00:27,  4.09it/s]
```

```text
batch accuracy 0.81357:  27%|██▋       | 43/157 [00:10<00:27,  4.09it/s]
```

```text
batch accuracy 0.81357:  28%|██▊       | 44/157 [00:10<00:27,  4.08it/s]
```

```text
batch accuracy 0.81319:  28%|██▊       | 44/157 [00:10<00:27,  4.08it/s]
```

```text
batch accuracy 0.81319:  29%|██▊       | 45/157 [00:10<00:27,  4.07it/s]
```

```text
batch accuracy 0.81420:  29%|██▊       | 45/157 [00:11<00:27,  4.07it/s]
```

```text
batch accuracy 0.81420:  29%|██▉       | 46/157 [00:11<00:27,  4.07it/s]
```

```text
batch accuracy 0.81350:  29%|██▉       | 46/157 [00:11<00:27,  4.07it/s]
```

```text
batch accuracy 0.81350:  30%|██▉       | 47/157 [00:11<00:27,  4.04it/s]
```

```text
batch accuracy 0.81250:  30%|██▉       | 47/157 [00:11<00:27,  4.04it/s]
```

```text
batch accuracy 0.81250:  31%|███       | 48/157 [00:11<00:27,  4.02it/s]
```

```text
batch accuracy 0.81505:  31%|███       | 48/157 [00:11<00:27,  4.02it/s]
```

```text
batch accuracy 0.81505:  31%|███       | 49/157 [00:11<00:26,  4.02it/s]
```

```text
batch accuracy 0.81531:  31%|███       | 49/157 [00:12<00:26,  4.02it/s]
```

```text
batch accuracy 0.81531:  32%|███▏      | 50/157 [00:12<00:26,  4.01it/s]
```

```text
batch accuracy 0.81495:  32%|███▏      | 50/157 [00:12<00:26,  4.01it/s]
```

```text
batch accuracy 0.81495:  32%|███▏      | 51/157 [00:12<00:26,  4.02it/s]
```

```text
batch accuracy 0.81520:  32%|███▏      | 51/157 [00:12<00:26,  4.02it/s]
```

```text
batch accuracy 0.81520:  33%|███▎      | 52/157 [00:12<00:26,  4.02it/s]
```

```text
batch accuracy 0.81663:  33%|███▎      | 52/157 [00:12<00:26,  4.02it/s]
```

```text
batch accuracy 0.81663:  34%|███▍      | 53/157 [00:12<00:25,  4.01it/s]
```

```text
batch accuracy 0.81771:  34%|███▍      | 53/157 [00:13<00:25,  4.01it/s]
```

```text
batch accuracy 0.81771:  34%|███▍      | 54/157 [00:13<00:25,  4.01it/s]
```

```text
batch accuracy 0.81818:  34%|███▍      | 54/157 [00:13<00:25,  4.01it/s]
```

```text
batch accuracy 0.81818:  35%|███▌      | 55/157 [00:13<00:25,  4.01it/s]
```

```text
batch accuracy 0.81892:  35%|███▌      | 55/157 [00:13<00:25,  4.01it/s]
```

```text
batch accuracy 0.81892:  36%|███▌      | 56/157 [00:13<00:25,  4.01it/s]
```

```text
batch accuracy 0.81880:  36%|███▌      | 56/157 [00:13<00:25,  4.01it/s]
```

```text
batch accuracy 0.81880:  36%|███▋      | 57/157 [00:13<00:24,  4.00it/s]
```

```text
batch accuracy 0.81843:  36%|███▋      | 57/157 [00:14<00:24,  4.00it/s]
```

```text
batch accuracy 0.81843:  37%|███▋      | 58/157 [00:14<00:24,  4.00it/s]
```

```text
batch accuracy 0.81912:  37%|███▋      | 58/157 [00:14<00:24,  4.00it/s]
```

```text
batch accuracy 0.81912:  38%|███▊      | 59/157 [00:14<00:24,  4.00it/s]
```

```text
batch accuracy 0.81797:  38%|███▊      | 59/157 [00:14<00:24,  4.00it/s]
```

```text
batch accuracy 0.81797:  38%|███▊      | 60/157 [00:14<00:24,  4.00it/s]
```

```text
batch accuracy 0.81890:  38%|███▊      | 60/157 [00:14<00:24,  4.00it/s]
```

```text
batch accuracy 0.81890:  39%|███▉      | 61/157 [00:14<00:23,  4.01it/s]
```

```text
batch accuracy 0.81981:  39%|███▉      | 61/157 [00:15<00:23,  4.01it/s]
```

```text
batch accuracy 0.81981:  39%|███▉      | 62/157 [00:15<00:23,  4.01it/s]
```

```text
batch accuracy 0.81994:  39%|███▉      | 62/157 [00:15<00:23,  4.01it/s]
```

```text
batch accuracy 0.81994:  40%|████      | 63/157 [00:15<00:23,  4.02it/s]
```

```text
batch accuracy 0.81958:  40%|████      | 63/157 [00:15<00:23,  4.02it/s]
```

```text
batch accuracy 0.81958:  41%|████      | 64/157 [00:15<00:23,  4.02it/s]
```

```text
batch accuracy 0.81995:  41%|████      | 64/157 [00:15<00:23,  4.02it/s]
```

```text
batch accuracy 0.81995:  41%|████▏     | 65/157 [00:15<00:22,  4.01it/s]
```

```text
batch accuracy 0.81960:  41%|████▏     | 65/157 [00:16<00:22,  4.01it/s]
```

```text
batch accuracy 0.81960:  42%|████▏     | 66/157 [00:16<00:22,  4.01it/s]
```

```text
batch accuracy 0.81973:  42%|████▏     | 66/157 [00:16<00:22,  4.01it/s]
```

```text
batch accuracy 0.81973:  43%|████▎     | 67/157 [00:16<00:22,  4.03it/s]
```

```text
batch accuracy 0.81962:  43%|████▎     | 67/157 [00:16<00:22,  4.03it/s]
```

```text
batch accuracy 0.81962:  43%|████▎     | 68/157 [00:16<00:21,  4.05it/s]
```

```text
batch accuracy 0.82133:  43%|████▎     | 68/157 [00:16<00:21,  4.05it/s]
```

```text
batch accuracy 0.82133:  44%|████▍     | 69/157 [00:16<00:21,  4.05it/s]
```

```text
batch accuracy 0.82210:  44%|████▍     | 69/157 [00:17<00:21,  4.05it/s]
```

```text
batch accuracy 0.82210:  45%|████▍     | 70/157 [00:17<00:21,  4.05it/s]
```

```text
batch accuracy 0.82240:  45%|████▍     | 70/157 [00:17<00:21,  4.05it/s]
```

```text
batch accuracy 0.82240:  45%|████▌     | 71/157 [00:17<00:21,  4.05it/s]
```

```text
batch accuracy 0.82075:  45%|████▌     | 71/157 [00:17<00:21,  4.05it/s]
```

```text
batch accuracy 0.82075:  46%|████▌     | 72/157 [00:17<00:20,  4.06it/s]
```

```text
batch accuracy 0.82063:  46%|████▌     | 72/157 [00:17<00:20,  4.06it/s]
```

```text
batch accuracy 0.82063:  46%|████▋     | 73/157 [00:17<00:20,  4.06it/s]
```

```text
batch accuracy 0.82116:  46%|████▋     | 73/157 [00:18<00:20,  4.06it/s]
```

```text
batch accuracy 0.82116:  47%|████▋     | 74/157 [00:18<00:20,  4.05it/s]
```

```text
batch accuracy 0.82104:  47%|████▋     | 74/157 [00:18<00:20,  4.05it/s]
```

```text
batch accuracy 0.82104:  48%|████▊     | 75/157 [00:18<00:20,  4.05it/s]
```

```text
batch accuracy 0.82093:  48%|████▊     | 75/157 [00:18<00:20,  4.05it/s]
```

```text
batch accuracy 0.82093:  48%|████▊     | 76/157 [00:18<00:20,  4.05it/s]
```

```text
batch accuracy 0.82183:  48%|████▊     | 76/157 [00:18<00:20,  4.05it/s]
```

```text
batch accuracy 0.82183:  49%|████▉     | 77/157 [00:18<00:19,  4.02it/s]
```

```text
batch accuracy 0.82171:  49%|████▉     | 77/157 [00:19<00:19,  4.02it/s]
```

```text
batch accuracy 0.82171:  50%|████▉     | 78/157 [00:19<00:19,  3.99it/s]
```

```text
batch accuracy 0.82180:  50%|████▉     | 78/157 [00:19<00:19,  3.99it/s]
```

```text
batch accuracy 0.82180:  50%|█████     | 79/157 [00:19<00:19,  3.99it/s]
```

```text
batch accuracy 0.82090:  50%|█████     | 79/157 [00:19<00:19,  3.99it/s]
```

```text
batch accuracy 0.82090:  51%|█████     | 80/157 [00:19<00:19,  4.01it/s]
```

```text
batch accuracy 0.82195:  51%|█████     | 80/157 [00:19<00:19,  4.01it/s]
```

```text
batch accuracy 0.82195:  52%|█████▏    | 81/157 [00:19<00:18,  4.01it/s]
```

```text
batch accuracy 0.82222:  52%|█████▏    | 81/157 [00:20<00:18,  4.01it/s]
```

```text
batch accuracy 0.82222:  52%|█████▏    | 82/157 [00:20<00:18,  4.00it/s]
```

```text
batch accuracy 0.82229:  52%|█████▏    | 82/157 [00:20<00:18,  4.00it/s]
```

```text
batch accuracy 0.82229:  53%|█████▎    | 83/157 [00:20<00:18,  4.00it/s]
```

```text
batch accuracy 0.82217:  53%|█████▎    | 83/157 [00:20<00:18,  4.00it/s]
```

```text
batch accuracy 0.82217:  54%|█████▎    | 84/157 [00:20<00:18,  3.99it/s]
```

```text
batch accuracy 0.82114:  54%|█████▎    | 84/157 [00:20<00:18,  3.99it/s]
```

```text
batch accuracy 0.82114:  54%|█████▍    | 85/157 [00:20<00:18,  4.00it/s]
```

```text
batch accuracy 0.82158:  54%|█████▍    | 85/157 [00:21<00:18,  4.00it/s]
```

```text
batch accuracy 0.82158:  55%|█████▍    | 86/157 [00:21<00:17,  4.00it/s]
```

```text
batch accuracy 0.82094:  55%|█████▍    | 86/157 [00:21<00:17,  4.00it/s]
```

```text
batch accuracy 0.82094:  55%|█████▌    | 87/157 [00:21<00:17,  4.00it/s]
```

```text
batch accuracy 0.82067:  55%|█████▌    | 87/157 [00:21<00:17,  4.00it/s]
```

```text
batch accuracy 0.82067:  56%|█████▌    | 88/157 [00:21<00:17,  4.00it/s]
```

```text
batch accuracy 0.82022:  56%|█████▌    | 88/157 [00:21<00:17,  4.00it/s]
```

```text
batch accuracy 0.82022:  57%|█████▋    | 89/157 [00:21<00:17,  3.96it/s]
```

```text
batch accuracy 0.82118:  57%|█████▋    | 89/157 [00:22<00:17,  3.96it/s]
```

```text
batch accuracy 0.82118:  57%|█████▋    | 90/157 [00:22<00:17,  3.94it/s]
```

```text
batch accuracy 0.82040:  57%|█████▋    | 90/157 [00:22<00:17,  3.94it/s]
```

```text
batch accuracy 0.82040:  58%|█████▊    | 91/157 [00:22<00:16,  3.94it/s]
```

```text
batch accuracy 0.82048:  58%|█████▊    | 91/157 [00:22<00:16,  3.94it/s]
```

```text
batch accuracy 0.82048:  59%|█████▊    | 92/157 [00:22<00:16,  3.95it/s]
```

```text
batch accuracy 0.82040:  59%|█████▊    | 92/157 [00:22<00:16,  3.95it/s]
```

```text
batch accuracy 0.82040:  59%|█████▉    | 93/157 [00:22<00:16,  3.95it/s]
```

```text
batch accuracy 0.82081:  59%|█████▉    | 93/157 [00:23<00:16,  3.95it/s]
```

```text
batch accuracy 0.82081:  60%|█████▉    | 94/157 [00:23<00:15,  3.96it/s]
```

```text
batch accuracy 0.82105:  60%|█████▉    | 94/157 [00:23<00:15,  3.96it/s]
```

```text
batch accuracy 0.82105:  61%|██████    | 95/157 [00:23<00:15,  3.96it/s]
```

```text
batch accuracy 0.82129:  61%|██████    | 95/157 [00:23<00:15,  3.96it/s]
```

```text
batch accuracy 0.82129:  61%|██████    | 96/157 [00:23<00:15,  3.96it/s]
```

```text
batch accuracy 0.82233:  61%|██████    | 96/157 [00:23<00:15,  3.96it/s]
```

```text
batch accuracy 0.82233:  62%|██████▏   | 97/157 [00:23<00:15,  3.96it/s]
```

```text
batch accuracy 0.82254:  62%|██████▏   | 97/157 [00:24<00:15,  3.96it/s]
```

```text
batch accuracy 0.82254:  62%|██████▏   | 98/157 [00:24<00:14,  3.96it/s]
```

```text
batch accuracy 0.82276:  62%|██████▏   | 98/157 [00:24<00:14,  3.96it/s]
```

```text
batch accuracy 0.82276:  63%|██████▎   | 99/157 [00:24<00:14,  3.97it/s]
```

```text
batch accuracy 0.82297:  63%|██████▎   | 99/157 [00:24<00:14,  3.97it/s]
```

```text
batch accuracy 0.82297:  64%|██████▎   | 100/157 [00:24<00:14,  3.98it/s]
```

```text
batch accuracy 0.82240:  64%|██████▎   | 100/157 [00:24<00:14,  3.98it/s]
```

```text
batch accuracy 0.82240:  64%|██████▍   | 101/157 [00:24<00:14,  3.98it/s]
```

```text
batch accuracy 0.82230:  64%|██████▍   | 101/157 [00:25<00:14,  3.98it/s]
```

```text
batch accuracy 0.82230:  65%|██████▍   | 102/157 [00:25<00:13,  4.00it/s]
```

```text
batch accuracy 0.82266:  65%|██████▍   | 102/157 [00:25<00:13,  4.00it/s]
```

```text
batch accuracy 0.82266:  66%|██████▌   | 103/157 [00:25<00:13,  4.01it/s]
```

```text
batch accuracy 0.82212:  66%|██████▌   | 103/157 [00:25<00:13,  4.01it/s]
```

```text
batch accuracy 0.82212:  66%|██████▌   | 104/157 [00:25<00:13,  4.01it/s]
```

```text
batch accuracy 0.82232:  66%|██████▌   | 104/157 [00:25<00:13,  4.01it/s]
```

```text
batch accuracy 0.82232:  67%|██████▋   | 105/157 [00:25<00:12,  4.03it/s]
```

```text
batch accuracy 0.82223:  67%|██████▋   | 105/157 [00:26<00:12,  4.03it/s]
```

```text
batch accuracy 0.82223:  68%|██████▊   | 106/157 [00:26<00:12,  4.06it/s]
```

```text
batch accuracy 0.82243:  68%|██████▊   | 106/157 [00:26<00:12,  4.06it/s]
```

```text
batch accuracy 0.82243:  68%|██████▊   | 107/157 [00:26<00:12,  4.05it/s]
```

```text
batch accuracy 0.82350:  68%|██████▊   | 107/157 [00:26<00:12,  4.05it/s]
```

```text
batch accuracy 0.82350:  69%|██████▉   | 108/157 [00:26<00:12,  4.06it/s]
```

```text
batch accuracy 0.82397:  69%|██████▉   | 108/157 [00:26<00:12,  4.06it/s]
```

```text
batch accuracy 0.82397:  69%|██████▉   | 109/157 [00:26<00:11,  4.08it/s]
```

```text
batch accuracy 0.82415:  69%|██████▉   | 109/157 [00:27<00:11,  4.08it/s]
```

```text
batch accuracy 0.82415:  70%|███████   | 110/157 [00:27<00:11,  4.09it/s]
```

```text
batch accuracy 0.82390:  70%|███████   | 110/157 [00:27<00:11,  4.09it/s]
```

```text
batch accuracy 0.82390:  71%|███████   | 111/157 [00:27<00:11,  4.10it/s]
```

```text
batch accuracy 0.82408:  71%|███████   | 111/157 [00:27<00:11,  4.10it/s]
```

```text
batch accuracy 0.82408:  71%|███████▏  | 112/157 [00:27<00:10,  4.11it/s]
```

```text
batch accuracy 0.82425:  71%|███████▏  | 112/157 [00:27<00:10,  4.11it/s]
```

```text
batch accuracy 0.82425:  72%|███████▏  | 113/157 [00:27<00:10,  4.13it/s]
```

```text
batch accuracy 0.82497:  72%|███████▏  | 113/157 [00:27<00:10,  4.13it/s]
```

```text
batch accuracy 0.82497:  73%|███████▎  | 114/157 [00:27<00:10,  4.10it/s]
```

```text
batch accuracy 0.82554:  73%|███████▎  | 114/157 [00:28<00:10,  4.10it/s]
```

```text
batch accuracy 0.82554:  73%|███████▎  | 115/157 [00:28<00:10,  4.09it/s]
```

```text
batch accuracy 0.82570:  73%|███████▎  | 115/157 [00:28<00:10,  4.09it/s]
```

```text
batch accuracy 0.82570:  74%|███████▍  | 116/157 [00:28<00:10,  4.09it/s]
```

```text
batch accuracy 0.82492:  74%|███████▍  | 116/157 [00:28<00:10,  4.09it/s]
```

```text
batch accuracy 0.82492:  75%|███████▍  | 117/157 [00:28<00:09,  4.11it/s]
```

```text
batch accuracy 0.82481:  75%|███████▍  | 117/157 [00:28<00:09,  4.11it/s]
```

```text
batch accuracy 0.82481:  75%|███████▌  | 118/157 [00:28<00:09,  4.10it/s]
```

```text
batch accuracy 0.82471:  75%|███████▌  | 118/157 [00:29<00:09,  4.10it/s]
```

```text
batch accuracy 0.82471:  76%|███████▌  | 119/157 [00:29<00:09,  4.09it/s]
```

```text
batch accuracy 0.82474:  76%|███████▌  | 119/157 [00:29<00:09,  4.09it/s]
```

```text
batch accuracy 0.82474:  76%|███████▋  | 120/157 [00:29<00:09,  4.08it/s]
```

```text
batch accuracy 0.82503:  76%|███████▋  | 120/157 [00:29<00:09,  4.08it/s]
```

```text
batch accuracy 0.82503:  77%|███████▋  | 121/157 [00:29<00:08,  4.07it/s]
```

```text
batch accuracy 0.82467:  77%|███████▋  | 121/157 [00:29<00:08,  4.07it/s]
```

```text
batch accuracy 0.82467:  78%|███████▊  | 122/157 [00:29<00:08,  4.01it/s]
```

```text
batch accuracy 0.82431:  78%|███████▊  | 122/157 [00:30<00:08,  4.01it/s]
```

```text
batch accuracy 0.82431:  78%|███████▊  | 123/157 [00:30<00:08,  3.97it/s]
```

```text
batch accuracy 0.82409:  78%|███████▊  | 123/157 [00:30<00:08,  3.97it/s]
```

```text
batch accuracy 0.82409:  79%|███████▉  | 124/157 [00:30<00:08,  3.96it/s]
```

```text
batch accuracy 0.82450:  79%|███████▉  | 124/157 [00:30<00:08,  3.96it/s]
```

```text
batch accuracy 0.82450:  80%|███████▉  | 125/157 [00:30<00:08,  3.96it/s]
```

```text
batch accuracy 0.82440:  80%|███████▉  | 125/157 [00:30<00:08,  3.96it/s]
```

```text
batch accuracy 0.82440:  80%|████████  | 126/157 [00:30<00:07,  3.96it/s]
```

```text
batch accuracy 0.82431:  80%|████████  | 126/157 [00:31<00:07,  3.96it/s]
```

```text
batch accuracy 0.82431:  81%|████████  | 127/157 [00:31<00:07,  3.95it/s]
```

```text
batch accuracy 0.82434:  81%|████████  | 127/157 [00:31<00:07,  3.95it/s]
```

```text
batch accuracy 0.82434:  82%|████████▏ | 128/157 [00:31<00:07,  3.95it/s]
```

```text
batch accuracy 0.82389:  82%|████████▏ | 128/157 [00:31<00:07,  3.95it/s]
```

```text
batch accuracy 0.82389:  82%|████████▏ | 129/157 [00:31<00:07,  3.95it/s]
```

```text
batch accuracy 0.82416:  82%|████████▏ | 129/157 [00:31<00:07,  3.95it/s]
```

```text
batch accuracy 0.82416:  83%|████████▎ | 130/157 [00:31<00:06,  3.95it/s]
```

```text
batch accuracy 0.82455:  83%|████████▎ | 130/157 [00:32<00:06,  3.95it/s]
```

```text
batch accuracy 0.82455:  83%|████████▎ | 131/157 [00:32<00:06,  3.95it/s]
```

```text
batch accuracy 0.82410:  83%|████████▎ | 131/157 [00:32<00:06,  3.95it/s]
```

```text
batch accuracy 0.82410:  84%|████████▍ | 132/157 [00:32<00:06,  3.94it/s]
```

```text
batch accuracy 0.82401:  84%|████████▍ | 132/157 [00:32<00:06,  3.94it/s]
```

```text
batch accuracy 0.82401:  85%|████████▍ | 133/157 [00:32<00:06,  3.94it/s]
```

```text
batch accuracy 0.82393:  85%|████████▍ | 133/157 [00:32<00:06,  3.94it/s]
```

```text
batch accuracy 0.82393:  85%|████████▌ | 134/157 [00:32<00:05,  3.95it/s]
```

```text
batch accuracy 0.82361:  85%|████████▌ | 134/157 [00:33<00:05,  3.95it/s]
```

```text
batch accuracy 0.82361:  86%|████████▌ | 135/157 [00:33<00:05,  3.96it/s]
```

```text
batch accuracy 0.82399:  86%|████████▌ | 135/157 [00:33<00:05,  3.96it/s]
```

```text
batch accuracy 0.82399:  87%|████████▋ | 136/157 [00:33<00:05,  3.97it/s]
```

```text
batch accuracy 0.82345:  87%|████████▋ | 136/157 [00:33<00:05,  3.97it/s]
```

```text
batch accuracy 0.82345:  87%|████████▋ | 137/157 [00:33<00:05,  3.99it/s]
```

```text
batch accuracy 0.82428:  87%|████████▋ | 137/157 [00:33<00:05,  3.99it/s]
```

```text
batch accuracy 0.82428:  88%|████████▊ | 138/157 [00:33<00:04,  4.00it/s]
```

```text
batch accuracy 0.82464:  88%|████████▊ | 138/157 [00:34<00:04,  4.00it/s]
```

```text
batch accuracy 0.82464:  89%|████████▊ | 139/157 [00:34<00:04,  4.02it/s]
```

```text
batch accuracy 0.82411:  89%|████████▊ | 139/157 [00:34<00:04,  4.02it/s]
```

```text
batch accuracy 0.82411:  89%|████████▉ | 140/157 [00:34<00:04,  4.03it/s]
```

```text
batch accuracy 0.82458:  89%|████████▉ | 140/157 [00:34<00:04,  4.03it/s]
```

```text
batch accuracy 0.82458:  90%|████████▉ | 141/157 [00:34<00:03,  4.05it/s]
```

```text
batch accuracy 0.82471:  90%|████████▉ | 141/157 [00:34<00:03,  4.05it/s]
```

```text
batch accuracy 0.82471:  90%|█████████ | 142/157 [00:34<00:03,  4.06it/s]
```

```text
batch accuracy 0.82452:  90%|█████████ | 142/157 [00:35<00:03,  4.06it/s]
```

```text
batch accuracy 0.82452:  91%|█████████ | 143/157 [00:35<00:03,  4.07it/s]
```

```text
batch accuracy 0.82476:  91%|█████████ | 143/157 [00:35<00:03,  4.07it/s]
```

```text
batch accuracy 0.82476:  92%|█████████▏| 144/157 [00:35<00:03,  4.10it/s]
```

```text
batch accuracy 0.82532:  92%|█████████▏| 144/157 [00:35<00:03,  4.10it/s]
```

```text
batch accuracy 0.82532:  92%|█████████▏| 145/157 [00:35<00:02,  4.11it/s]
```

```text
batch accuracy 0.82556:  92%|█████████▏| 145/157 [00:35<00:02,  4.11it/s]
```

```text
batch accuracy 0.82556:  93%|█████████▎| 146/157 [00:35<00:02,  4.13it/s]
```

```text
batch accuracy 0.82568:  93%|█████████▎| 146/157 [00:36<00:02,  4.13it/s]
```

```text
batch accuracy 0.82568:  94%|█████████▎| 147/157 [00:36<00:02,  4.15it/s]
```

```text
batch accuracy 0.82549:  94%|█████████▎| 147/157 [00:36<00:02,  4.15it/s]
```

```text
batch accuracy 0.82549:  94%|█████████▍| 148/157 [00:36<00:02,  4.17it/s]
```

```text
batch accuracy 0.82561:  94%|█████████▍| 148/157 [00:36<00:02,  4.17it/s]
```

```text
batch accuracy 0.82561:  95%|█████████▍| 149/157 [00:36<00:01,  4.16it/s]
```

```text
batch accuracy 0.82615:  95%|█████████▍| 149/157 [00:36<00:01,  4.16it/s]
```

```text
batch accuracy 0.82615:  96%|█████████▌| 150/157 [00:36<00:01,  4.13it/s]
```

```text
batch accuracy 0.82657:  96%|█████████▌| 150/157 [00:37<00:01,  4.13it/s]
```

```text
batch accuracy 0.82657:  96%|█████████▌| 151/157 [00:37<00:01,  4.13it/s]
```

```text
batch accuracy 0.82638:  96%|█████████▌| 151/157 [00:37<00:01,  4.13it/s]
```

```text
batch accuracy 0.82638:  97%|█████████▋| 152/157 [00:37<00:01,  4.14it/s]
```

```text
batch accuracy 0.82639:  97%|█████████▋| 152/157 [00:37<00:01,  4.14it/s]
```

```text
batch accuracy 0.82639:  97%|█████████▋| 153/157 [00:37<00:00,  4.14it/s]
```

```text
batch accuracy 0.82670:  97%|█████████▋| 153/157 [00:37<00:00,  4.14it/s]
```

```text
batch accuracy 0.82670:  98%|█████████▊| 154/157 [00:37<00:00,  4.15it/s]
```

```text
batch accuracy 0.82681:  98%|█████████▊| 154/157 [00:38<00:00,  4.15it/s]
```

```text
batch accuracy 0.82681:  99%|█████████▊| 155/157 [00:38<00:00,  4.16it/s]
```

```text
batch accuracy 0.82662:  99%|█████████▊| 155/157 [00:38<00:00,  4.16it/s]
```

```text
batch accuracy 0.82662:  99%|█████████▉| 156/157 [00:38<00:00,  4.16it/s]
```

```text
batch accuracy 0.82660:  99%|█████████▉| 156/157 [00:38<00:00,  4.16it/s]
```

```text
batch accuracy 0.82660: 100%|██████████| 157/157 [00:38<00:00,  4.09it/s]
```

```text
Эпоха 3: val top-1 = 0.8266
```


## Ячейка 16

```python
import json
import matplotlib.pyplot as plt

results = {
    "device": DEVICE, "img_size": IMG_SIZE, "lora_r": 8, "lora_alpha": 16,
    "trainable_params": int(n_lora + n_head), "total_params": int(n_all),
    "linear_probe_train_acc": probe_train_acc,
    "linear_probe_val_acc": probe_val_acc,
    "history": history,
}
print(f"{'Этап':<28} | {'train acc':>9} | {'val top-1':>9} | {'время, с':>9}")
print(f"{'Линейный пробник (заморожен)':<28} | {probe_train_acc:9.4f} | {probe_val_acc:9.4f} |")
for h in history:
    print(f"{'LoRA эпоха ' + str(h['epoch']):<28} | {h['train_acc']:9.4f} | {h['val_acc']:9.4f} | {h['seconds']:9.0f}")

fig, ax = plt.subplots(figsize=(8, 4))
epochs = [h["epoch"] for h in history]
ax.plot(epochs, [h["val_acc"] for h in history], marker="o", label="LoRA, val top-1")
ax.plot(epochs, [h["train_acc"] for h in history], marker="s", label="LoRA, train top-1")
ax.set_xlabel("Эпоха")
ax.set_ylabel("Accuracy")
ax.set_title("DINOv2 ViT-S/14 + LoRA(r=8) на TinyImageNet-200, вход 112, MPS")
ax.set_xticks(epochs)
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()

(ART / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("Сохранено:", ART / "results.json")
```

```text
Этап                         | train acc | val top-1 |  время, с
Линейный пробник (заморожен) |    0.7350 |    0.6522 |
LoRA эпоха 1                 |    0.6853 |    0.7643 |       818
LoRA эпоха 2                 |    0.7748 |    0.8079 |       894
LoRA эпоха 3                 |    0.8347 |    0.8266 |       890
```

![cell 16](lab5_files/lab5_cell16_1.png)

```text
Сохранено: /Users/yegor/lab5-local/artifacts/results.json
```


## Ячейка 17

## 5. Выводы

1. **Результат.** При одинаковом входе 112×112 и одинаковой обработке валидации точность top-1 у LoRA выше, чем у линейного классификатора на замороженных признаках. Значения на валидации: классификатор 0,6522; LoRA после первой эпохи 0,7643; после второй 0,8079; после третьей 0,8266. Разница третьей эпохи с классификатором равна 0,1744, или 17,44 п.п. В относительных единицах это 26,7%, но корректнее сообщать разницу в процентных пунктах.
2. **Доля обновляемых параметров.** Обновлялось 224 456 параметров из 22 281 032, то есть 1,01% от общего числа: 147 456 в адаптерах qkv и 77 000 в голове. Веса DINOv2 не обновлялись. Веса адаптера и головы сохранены отдельно в файлах `lora_epoch1.pt`, `lora_epoch2.pt`, `lora_epoch3.pt` по 886 КБ.
3. **Изменение точности по эпохам.** Прирост валидационной точности снижается: 11,21 п.п. за первую эпоху, ещё 4,36 п.п. за вторую и 1,87 п.п. за третью. Признаков переобучения за три эпохи нет: точность на обучении со случайными преобразованиями равна 0,8347 при валидационных 0,8266. Скорость обучения по косинусному расписанию к концу третьей эпохи снижается до нуля, поэтому третья эпоха показывает предел именно этого расписания, а не предел метода.
4. **Точность линейного классификатора на обучении.** У классификатора точность на обучении равна 0,7350, у первой эпохи LoRA на обучении 0,6853. Противоречия здесь нет. Классификатор обучался на признаках без случайных преобразований, картинки отличались только обрезкой по центру. LoRA обучалась на случайно обрезанных и отражённых картинках, то есть на более сложной версии тех же данных на каждой эпохе. Сравнивать варианты нужно на валидации, где условия одинаковые, и там LoRA лучше уже после первой эпохи.
5. **Вход 112.** Исходные картинки имеют размер 64×64, поэтому вход 224 не добавляет информации, а только увеличивает число векторов с 65 до 257 и цену эпохи примерно вчетверо. Абсолютные значения этой работы нельзя напрямую сравнивать с опубликованными результатами DINOv2 на ImageNet при входе 224. Внутри работы вход и предобработка у обоих вариантов одинаковые, поэтому их сравнение корректно.
6. **Адаптер на всей матрице qkv.** Адаптер меняет всю объединённую проекцию qkv, включая проекцию ключей K, тогда как в исходном описании LoRA обновляются только проекции Q и V. Отдельного измерения цены этого упрощения в работе нет.
7. **Время и ограничения.** Эпоха на MPS заняла 818, 894 и 890 секунд, около 15 минут. Для этой задачи компьютера оказалось достаточно. До использования в продукте не проверены: подбор ранга повторными запусками, сравнение с полным дообучением по качеству и расходу памяти, вход 224, присоединение приращения $\Delta W$ к весам qkv.

Итог: обученная только на 1,01% параметров модель с адаптером ранга 8 даёт точность top-1 0,8266 на валидации TinyImageNet-200. Это на 17,44 п.п. выше линейного классификатора на тех же замороженных признаках (0,6522).

## Ячейка 18

## 6. Контрольные вопросы и ответы

**1. Как LoRA обучается, если веса сети не обновляются?** Градиенты по весам сети не вычисляются и сами веса не меняются. Обратное распространение сигнала сквозь слои сети при этом выполняется: без него градиент не доходит от выхода до матриц адаптера внутри блоков. По времени и памяти эпоха LoRA близка к полному обучению, потому что прямые и обратные вычисления те же. Экономия состоит в числе обновляемых параметров и в размере сохраняемых весов адаптера.

**2. Зачем матрицу B начинать с нулей?** Чтобы добавление адаптера не меняло работу сети в начальный момент. Это проверено в ячейке 6: разница признаков до и после внедрения равна ровно 0. При случайной начальной матрице B первые шаги обучения портили бы выходные признаки предобученной сети, и голове пришлось бы заново приспосабливаться к изменившемуся входу.

**3. Что определяют ранг r и масштаб alpha/r?** Ранг ограничивает множество матриц, которые может построить адаптер: при r = 8 приращение $\Delta W$ имеет ранг не выше 8 в каждой проекции. Масштаб alpha/r задаёт размер шага приращения относительно базового веса независимо от ранга, в работе это 16/8 = 2. С ростом ранга растёт число параметров адаптера. Значения r = 8 и alpha = 16 выбраны заранее и отдельно не проверялись.

**4. Почему линейный классификатор отстаёт от LoRA на тех же признаках?** У классификатора признаки фиксированы и получены сетью, обученной для другой задачи. LoRA меняет сами признаки под классы TinyImageNet в ходе обучения во всех 12 блоках. Разница 17,44 п.п. измерена для пары «вход 112 и этот набор классов». На другие задачи и входы эта цифра не переносится без новых измерений.

**5. Чем LoRA отличается от полного дообучения в этой работе?** При полном дообучении обновлялись бы все 22,28 млн параметров и для продолжения обучения нужно было бы сохранять все веса. Здесь обновляется 1,01% параметров, а файлы с весами адаптера и головы занимают 886 КБ. Полное дообучение в работе не запускалось, поэтому вывод о его качестве сделать нельзя. Измерено только сравнение с линейным классификатором.

**6. Можно ли убрать адаптер при использовании модели без изменения результата?** Да. Приращение $\Delta W = (\alpha/r) \cdot BA$ можно один раз прибавить к весам qkv после обучения. Получается обычная сеть DINOv2 без дополнительных операций на каждом предсказании. В работе так не делалось: веса адаптера и головы сохранены отдельно, совпадение выходов после слияния не проверялось.

**7. Почему функция потерь на третьей эпохе равна 1,50 при точности 0,83?** Из-за сглаживания меток с коэффициентом 0.1 целевое распределение никогда не является полностью сосредоточенным на одном классе, поэтому даже при правильном предсказании функция потерь не бывает равна нулю. Значение функции потерь в этой работе показывает только изменение внутри одного запуска и не сравнивается со значениями без сглаживания.

**8. Какие ограничения есть у выводов работы?** Один запуск с одним зерном генератора случайных чисел, три эпохи с косинусным расписанием до нуля, один ранг 8 без сравнения с другими рангами, только вход 112, адаптер на всей матрице qkv вместо отдельных проекций Q и V и измерения только на одной машине с MPS. Что можно проверить дальше, перечислено в пункте 7 выводов.
