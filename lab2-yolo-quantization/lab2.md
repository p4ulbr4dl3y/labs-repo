## Ячейка 1

# Лабораторная работа № 2

## Квантование нейросетевых моделей на примере YOLOv10

**Цели работы:** изучить форматы FP32, FP16 и INT8; реализовать функцию квантования;
выполнить квантование обученного детектора; сравнить размер моделей, время обработки
и качество обнаружения объектов в одинаковых условиях.

**Отчёт:** выполненный ноутбук, итоговая таблица, ответы на вопросы к экспериментам
и на контрольные вопросы.

## Ячейка 2

```python
import os
import platform
import sys
import time
import shutil
from pathlib import Path
import numpy as np
import torch
import ultralytics
import onnxruntime as ort
import matplotlib.pyplot as plt

DEVICE = "cpu"
IMGSZ = 640
THREADS = 1
ARTIFACT_DIR = Path("./lr2").resolve()
ARTIFACT_DIR.mkdir(exist_ok=True)
torch.set_num_threads(THREADS)
print("Python:", sys.version.split()[0], "| ОС:", platform.platform())
print("Процессор:", platform.processor(), "| логических CPU:", os.cpu_count())
print("PyTorch:", torch.__version__, "| Ultralytics:", ultralytics.__version__,
      "| ONNX Runtime:", ort.__version__)
print("Устройство:", DEVICE, "| потоков PyTorch/ORT:", THREADS)
```

```text
Python: 3.12.13 | ОС: macOS-27.3-arm64-arm-64bit
Процессор: arm | логических CPU: 8
PyTorch: 2.15.0 | Ultralytics: 8.4.244 | ONNX Runtime: 1.32.0
Устройство: cpu | потоков PyTorch/ORT: 1
```


## Ячейка 3

## 1. Введение

**Снижение точности представления** позволяет использовать меньше битов
для хранения весов и активаций.
В этой работе рассматриваются перевод в FP16 и целочисленное квантование INT8.
Термин «квантование» далее используется в этом широком практическом смысле;
аффинные формулы раздела 2 относятся именно к целочисленному варианту.

| Формат | Структура | Диапазон и точность | Роль в работе |
|---|---|---|---|
| FP32 | знак — 1 бит, экспонента — 8 бит, дробная часть — 23 бита | максимальное конечное значение ≈3,4·10³⁸; относительная точность порядка 10⁻⁷ | эталон |
| FP16 | знак — 1 бит, экспонента — 5 бит, дробная часть — 10 бит | максимальное конечное значение — 65 504; относительная точность порядка 10⁻³ для нормальных чисел | уменьшение объёма весов |
| INT8 | целое число со знаком, 8 бит | −128…127; вещественный диапазон задаётся масштабом и нулевой точкой | статическое PTQ |

Полный перевод массива весов из FP32 в FP16 уменьшает его объём вдвое,
в INT8 — вчетверо. **Размер файла** может уменьшиться в другом отношении: помимо весов, файл содержит
описание графа, метаданные и параметры квантования. Некоторые операции сохраняют
точность FP32. При выполнении модели память требуется также для промежуточных
активаций и рабочих буферов.

Квантование применяют, когда необходимо сократить расход памяти, энергопотребление
или время отклика:
в мобильных устройствах, камерах и встраиваемых системах, а также при выполнении
моделей на центральных и графических процессорах.
Ускорение зависит от процессора, поддерживаемых инструкций, реализации операторов
и накладных расходов; отсутствие ускорения тоже допустимый результат.
Потеря качества не имеет универсального диапазона: её нужно измерить.

## Ячейка 4

## 2. Теория: как устроено квантование

### 2.1. Аффинная схема

$$q=\operatorname{clip}(\operatorname{round}(x/s)+z,q_{\min},q_{\max}),
\qquad \hat x=s(q-z).$$

$s>0$ — шаг квантования (scale); $z$ — целочисленная нулевая точка
(zero point), которой соответствует вещественный ноль; $\hat x$ — восстановленное значение.
Сначала выполняется округление, затем ограничение диапазона.
В PyTorch значения, находящиеся ровно посередине между двумя целыми числами,
округляются к ближайшему чётному целому.

**Аффинный вариант INT8:** $q_{\min}=-128,\ q_{\max}=127$.
Чтобы ноль можно было представить точно, выбираем $l=\min(\min x,0)$ и $u=\max(\max x,0)$:

$$s=(u-l)/255,\qquad
z=\operatorname{clip}(\operatorname{round}(-128-l/s),-128,127).$$

Нулевая точка может отличаться от нуля, но это не обязательное условие.
Такая схема полезна, например, для неотрицательных активаций после ReLU.

**Симметричный вариант в этой работе:** $a=\max|x|$, $s=a/127$, $z=0$,
рабочие коды $-127,\ldots,127$; код −128 не используется.
Такой выбор обеспечивает симметричный рабочий диапазон внутри диапазона INT8.
Симметричная схема часто удобна для весов, распределённых около нуля.

Если все входные значения нулевые, отдельно устанавливаем $s=1,\ z=0,\ q=0$.
Если все элементы тензора равны одному ненулевому числу, включение нуля в диапазон
обеспечивает ненулевую разность между его границами.
Учебная функция поддерживает только <code>bits=8</code>. На вход подаётся непустой
одномерный тензор типа <code>float32</code>, все элементы которого являются конечными числами.

**Погрешность.** При округлении до ближайшего представимого уровня без насыщения
выполняется неравенство $|x-\hat x|\le s/2$ с учётом погрешности вычислений.
При выходе за пределы рабочего диапазона ограничение значений (clipping)
может привести к большей ошибке.
Около нуля относительная ошибка $|x-\hat x|/|x|$ может быть велика;
для $x=0$ она не определена. Одна лишь относительная ошибка не определяет качество детектора.

**Квантование тензора целиком (per-tensor)** использует одну пару $(s,z)$.
**Поканальное квантование (per-channel)** использует отдельную пару для каждого канала. Разные выходные каналы свёртки могут иметь разные масштабы;
поканальная схема позволяет выбирать параметры квантования с учётом этих различий.

### 2.2. PTQ, калибровка и QAT

**PTQ (Post-Training Quantization)** — квантование уже обученной модели
без дополнительного обучения.
Для целочисленного представления весов сначала выбирают диапазон и параметры квантования,
затем преобразуют значения. Для активаций диапазоны определяют:

- динамически — во время выполнения; это добавляет вычисления, но не требует
  предварительной калибровки;
- статически — заранее, по репрезентативным входным данным. Во время калибровки
  оцениваются распределения активаций. Для выбора диапазонов используют, например,
  метод минимумов и максимумов (MinMax), энтропийные методы или методы на основе процентилей.

ONNX может представлять квантование узлами QuantizeLinear/DequantizeLinear
(Q/DQ) или квантованными операторами (QOperator). В этой работе используется
статическое квантование в INT8 при экспорте средствами Ultralytics.
Параметры квантования и типы данных проверяем в полученном графе.
Для демонстрации берём четыре изображения COCO8 train, для оценки — четыре **других**
изображения COCO8 val. Для достоверного исследования нужны репрезентативные выборки значительно большего
объёма. Калибровочная и оценочная выборки не должны пересекаться.

**QAT (Quantization-Aware Training)** — обучение с имитацией квантования
при прямом проходе (fake quantization).
Веса адаптируются к снижению точности. Это может уменьшить потерю качества относительно
PTQ, но требует данных, настройки и вычислений и не гарантирует улучшения.
В обязательной части работы используется только PTQ.

## Ячейка 5

### Эксперимент 1. Ручное квантование тензора

**TODO 1: реализуйте основные шаги квантования в подготовленных функциях.**
Замените каждую отмеченную строку <code>raise NotImplementedError(...)</code>
своим кодом. Можно использовать несколько строк и промежуточные переменные.

1. В симметричной ветви вычислите шаг <code>s</code> по разделу 2.1.
   Максимальное абсолютное значение <code>a</code> уже найдено.
2. Реализуйте преобразование <code>values</code> в целые коды <code>q</code>:
   масштабирование, округление, сдвиг на нулевую точку, ограничение диапазона
   и перевод в <code>torch.int8</code>. Этот блок должен работать в обоих режимах,
   используя выбранные выше <code>s</code>, <code>z</code>, <code>lower</code> и <code>upper</code>.
3. В <code>dequantize_tensor</code> вычислите <code>restored</code> по формуле
   деквантования. Переменная <code>values</code> здесь содержит коды, уже переведённые
   в вещественный тип.

**Опора:** формулы раздела 2.1; операции <code>torch.round</code>,
<code>torch.clamp</code> и <code>Tensor.to</code>. Операции над тензором выполняются
поэлементно, поэтому цикл по его элементам не нужен.

**Уже готово:** проверки входных данных, обработка нулевого тензора,
выбор параметров аффинной схемы и безопасное приведение входных данных к вещественному типу.

После реализации выполните ячейку с функциями и следующую ячейку с проверками.
Она проверит оба режима квантования и построит графики сигнала и ошибки.
Объясните, почему восстановленный сигнал немного отличается от исходного.

**По желанию:** разберите готовую аффинную схему по формулам раздела 2.1.

## Ячейка 6

```python
# TODO 1: реализуйте отмеченные части алгоритма.
def quantize_tensor(x, bits=8, symmetric=True):
    # Готовая часть: проверка данных и обработка нулевого тензора.
    if (bits != 8 or not isinstance(x, torch.Tensor) or x.dtype != torch.float32
            or x.ndim != 1 or x.numel() == 0 or not bool(torch.isfinite(x).all())):
        raise ValueError("Нужен непустой одномерный тензор float32 с конечными значениями; bits=8")
    values = x.to(torch.float64)
    a = float(values.abs().max())
    if a == 0:
        return torch.zeros_like(x, dtype=torch.int8), 1.0, 0

    if symmetric:
        z, lower, upper = 0, -127, 127
        s = a / 127
    else:
        # Готовая аффинная схема: самостоятельно реализовывать её не нужно.
        lo = min(float(values.min()), 0.0)
        hi = max(float(values.max()), 0.0)
        s = (hi-lo)/255
        z = int(max(-128, min(127, round(-128-lo/s))))
        lower, upper = -128, 127

    q = torch.clamp(torch.round(values / s) + z, lower, upper).to(torch.int8)
    return q, float(s), int(z)


def dequantize_tensor(q, s, z):
    # До вычитания переводим целые коды в вещественный тип.
    values = q.to(torch.float64)
    restored = (values - z) * s
    return restored.to(torch.float32)
```


## Ячейка 7

```python
torch.manual_seed(0)
t = torch.linspace(0, 4 * torch.pi, 512)
x = torch.sin(t) + 0.5 * torch.sin(3*t) + 0.05 * torch.randn(512)
cases = [x, torch.zeros(8), torch.ones(8), -torch.ones(8),
         torch.tensor([1., 2.]), torch.tensor([-2., -1.]),
         torch.tensor([-1., 0., 1.])]
try:
    for signal in cases:
        for symmetric in (True, False):
            q, s, z = quantize_tensor(signal, symmetric=symmetric)
            restored = dequantize_tensor(q, s, z)
            assert q.dtype == torch.int8 and q.shape == signal.shape
            assert type(s) is float and np.isfinite(s) and s > 0
            assert type(z) is int and -128 <= z <= 127
            if symmetric:
                assert z == 0 and int(q.min()) >= -127
            assert restored.dtype == torch.float32 and torch.isfinite(restored).all()
            tol = 2e-6 * max(1., float(signal.abs().max()))
            assert float((signal-restored).abs().max()) <= s/2 + tol
    for invalid in [torch.tensor([]), torch.tensor([float("nan")]),
                    torch.tensor([float("inf")]), torch.ones(2, 2),
                    torch.ones(2, dtype=torch.int64)]:
        try:
            quantize_tensor(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Ожидался ValueError для неподходящего входа")
    try:
        quantize_tensor(x, bits=16)
    except ValueError:
        pass
    else:
        raise AssertionError("Поддерживается только bits=8")
    print("Оба режима и особые случаи проверены.")
    q, s, z = quantize_tensor(x)
    x_hat = dequantize_tensor(q, s, z)
    err = (x-x_hat).abs()
    print(f"scale={s:.6g}, zero_point={z}, max error={float(err.max()):.6g}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(x, label="исходный сигнал")
    axes[0].plot(x_hat, label="восстановленный", alpha=.7)
    axes[0].legend()
    axes[1].plot(err, label="абсолютная ошибка")
    axes[1].axhline(s/2, ls="--", color="k", label="s/2")
    axes[1].legend()
    plt.tight_layout()
    plt.show()
except NotImplementedError as e:
    print("TODO 1 ещё не выполнен:", e)
```

```text
Оба режима и особые случаи проверены.
scale=0.00958897, zero_point=0, max error=0.00478208
```

![cell 7](lab2_files/lab2_cell7_1.png)


## Ячейка 8

#### Ответ: эксперимент 1

После восстановления сигнал не совпадает с исходным на величину до s/2. Причина в округлении: каждое значение заменяется ближайшим уровнем сетки из 256 уровней с шагом s. В нашем запуске s = 0,009589, z = 0, максимальная ошибка 0,00478 при s/2 = 0,00479. Всё, что мельче шага сетки, включая наложенный шум, теряется: восстановить его по целым кодам уже нельзя. Ячейка проверки выше пройдена для обоих режимов, а также для нулевого и постоянного тензоров.

## Ячейка 9

## 3. Окружение и модель YOLOv10

YOLOv10 — детектор, опубликованный в 2024 году. В архитектуре предусмотрена
ветвь для инференса без NMS (подавления немаксимумов) и дополнительные ветви обучения.
Для YOLOv10n в таблице характеристик Ultralytics указаны 2,3 млн параметров,
6,7 GFLOPs (миллиардов операций с плавающей точкой при заданном входе)
и AP=38,5 на COCO, то есть 0,385 на шкале 0…1.
Числа из журнала конкретной реализации могут отличаться: при сравнении учитывайте режим выходного блока детектора (головы),
форму входного тензора и выполненные преобразования модели.

**Объединение слоёв (fusion)** включает объединение свёртки и пакетной нормализации
(Conv + BatchNorm), преобразование некоторых блоков модели и удаление неиспользуемой
ветви выходного блока. Поэтому изменение числа параметров нельзя
объяснять только объединением свёрток с BatchNorm. Файл сохранённой модели может содержать веса в формате FP16, хотя после загрузки
вычисления выполняются в FP32. Ниже проверяем фактические типы данных.

**Формат выхода:** плотный тензор (B,4+C,N) содержит координаты и оценки C классов
до окончательного отбора; (B,K,6) — отобранные рамки с координатами, оценкой
уверенности и номером класса. Плотный тензор содержит промежуточные предсказания. Сравнивать элементы можно только
при совпадении их смысла и порядка. Сортировка итоговых рамок может измениться
даже при близких предсказаниях; основным показателем качества в этом случае служит mAP.

В этой работе используется режим <code>nms=None</code>: модель возвращает плотные
предсказания, а обёртка выполняет подавление немаксимумов (NMS).
Режим без NMS, задаваемый параметром <code>nms=False</code>, можно исследовать отдельно,
одинаково настроив все сравниваемые варианты.

Источники: [YOLOv10](https://docs.ultralytics.com/models/yolov10),
[fusion](https://docs.ultralytics.com/reference/nn/tasks/#ultralytics.nn.tasks.BaseModel.fuse),
[экспорт](https://docs.ultralytics.com/modes/export).

## Ячейка 10

```python
from ultralytics import YOLO

# Предобученная модель скачивается при первом запуске.
model = YOLO("yolov10n.pt")
model.model.to(DEVICE).float().eval()
model.info()
n_params = sum(p.numel() for p in model.model.parameters())
n_linear = sum(isinstance(m, torch.nn.Linear) for m in model.model.modules())
n_conv = sum(isinstance(m, torch.nn.Conv2d) for m in model.model.modules())
head = model.model.model[-1]
print("Голова:", type(head).__name__, "| end2end:", getattr(head, "end2end", None))
print("До fusion: параметров:", n_params, "| Conv2d:", n_conv, "| Linear:", n_linear)
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 0% ──────────── 32.0KB/5.6MB 55.1KB/s 0.2s<1:43
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 1% ──────────── 80.0KB/5.6MB 155.6KB/s 0.3s<36.3s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 3% ──────────── 176.0KB/5.6MB 286.7KB/s 0.5s<19.3s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 8% ━─────────── 512.0KB/5.6MB 2.2MB/s 0.6s<2.3s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 13% ━╸────────── 800.0KB/5.6MB 1.3MB/s 0.8s<3.6s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 15% ━╸────────── 880.0KB/5.6MB 337.3KB/s 1.0s<14.4s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 20% ━━────────── 1.1/5.6MB 1.8MB/s 1.2s<2.5s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 24% ━━╸───────── 1.4/5.6MB 1.1MB/s 1.3s<3.7s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 25% ━━━───────── 1.4/5.6MB 381.6KB/s 1.5s<11.1s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 28% ━━━───────── 1.6/5.6MB 1.0MB/s 1.7s<4.0s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 31% ━━━╸──────── 1.7/5.6MB 486.6KB/s 1.9s<8.1s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 33% ━━━━──────── 1.9/5.6MB 618.9KB/s 2.0s<6.1s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 36% ━━━━──────── 2.0/5.6MB 1.4MB/s 2.1s<2.5s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 38% ━━━━╸─────── 2.1/5.6MB 633.0KB/s 2.3s<5.6s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 39% ━━━━╸─────── 2.2/5.6MB 668.4KB/s 2.4s<5.2s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 42% ━━━━━─────── 2.4/5.6MB 712.2KB/s 2.6s<4.6s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 45% ━━━━━─────── 2.5/5.6MB 1.1MB/s 2.7s<2.8s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 47% ━━━━━╸────── 2.6/5.6MB 699.0KB/s 2.9s<4.3s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 50% ━━━━━━────── 2.8/5.6MB 1017.3KB/s 3.1s<2.8s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 53% ━━━━━━────── 3.0/5.6MB 1.0MB/s 3.2s<2.5s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 56% ━━━━━━╸───── 3.2/5.6MB 776.6KB/s 3.4s<3.2s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 57% ━━━━━━╸───── 3.2/5.6MB 672.0KB/s 3.6s<3.6s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 60% ━━━━━━━───── 3.4/5.6MB 1.4MB/s 3.7s<1.5s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 62% ━━━━━━━───── 3.5/5.6MB 703.9KB/s 3.8s<3.1s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 62% ━━━━━━━╸──── 3.5/5.6MB 602.9KB/s 4.0s<3.5s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 64% ━━━━━━━╸──── 3.6/5.6MB 605.1KB/s 4.1s<3.4s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 65% ━━━━━━━╸──── 3.7/5.6MB 638.0KB/s 4.2s<3.1s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 67% ━━━━━━━━──── 3.8/5.6MB 1.1MB/s 4.3s<1.7s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 69% ━━━━━━━━──── 3.9/5.6MB 1.0MB/s 4.4s<1.7s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 70% ━━━━━━━━──── 4.0/5.6MB 571.2KB/s 4.6s<2.9s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 72% ━━━━━━━━╸─── 4.0/5.6MB 635.8KB/s 4.7s<2.5s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 73% ━━━━━━━━╸─── 4.1/5.6MB 605.3KB/s 4.8s<2.5s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 74% ━━━━━━━━╸─── 4.2/5.6MB 563.0KB/s 5.0s<2.5s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 76% ━━━━━━━━━─── 4.3/5.6MB 520.3KB/s 5.2s<2.6s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 79% ━━━━━━━━━╸── 4.4/5.6MB 651.9KB/s 5.4s<1.8s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 80% ━━━━━━━━━╸── 4.5/5.6MB 584.6KB/s 5.5s<1.9s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 82% ━━━━━━━━━╸── 4.6/5.6MB 614.8KB/s 5.7s<1.6s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 83% ━━━━━━━━━━── 4.7/5.6MB 596.2KB/s 5.8s<1.5s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 85% ━━━━━━━━━━── 4.8/5.6MB 606.6KB/s 6.0s<1.4s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 86% ━━━━━━━━━━── 4.8/5.6MB 562.0KB/s 6.1s<1.4s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 88% ━━━━━━━━━━╸─ 4.9/5.6MB 628.8KB/s 6.2s<1.1s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 90% ━━━━━━━━━━╸─ 5.0/5.6MB 708.2KB/s 6.4s<0.8s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 92% ━━━━━━━━━━━─ 5.2/5.6MB 687.7KB/s 6.6s<0.6s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 93% ━━━━━━━━━━━─ 5.2/5.6MB 698.6KB/s 6.7s<0.5s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 95% ━━━━━━━━━━━─ 5.3/5.6MB 632.1KB/s 6.8s<0.4s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 97% ━━━━━━━━━━━╸ 5.4/5.6MB 1.1MB/s 6.9s<0.2s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 98% ━━━━━━━━━━━╸ 5.5/5.6MB 549.9KB/s 7.1s<0.2s
```

```text
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov10n.pt to 'yolov10n.pt': 100% ━━━━━━━━━━━━ 5.6MB 795.0KB/s 7.2s
```

```text
YOLOv10n summary: 223 layers, 2,775,520 parameters, 0 gradients, 8.8 GFLOPs
```

```text
Голова: v10Detect | end2end: False
До fusion: параметров: 2775520 | Conv2d: 108 | Linear: 0
```


## Ячейка 11

### Эксперимент 2. Файл, веса и память

Объём весов заданного типа оценивается как $N_{\text{параметров}}\times
\text{байтов на параметр}$: FP32 — 4, FP16 — 2, INT8 — 1.
Это **не полный объём памяти, необходимый для выполнения модели**: нужны активации, буферы и рабочие области операторов.
Файл включает также структуру и служебные данные. Сравнение файлов .pt и ONNX не позволяет выделить только влияние точности:
эти файлы могут содержать разные ветви и по-разному представлять структуру модели.

**Задание:** рассчитайте объём весов в форматах FP32 и FP16. Проверьте типы данных
в файле и в оперативной памяти. Для расчёта коэффициента сжатия далее сравнивайте
только три ONNX-файла.

## Ячейка 12

```python
pt_path = Path(model.ckpt_path).resolve()
size_file_mb = pt_path.stat().st_size / 1e6
size_fp32_mb, size_fp16_mb = n_params*4/1e6, n_params*2/1e6
ram_mb = sum(p.numel()*p.element_size() for p in model.model.parameters())/1e6
print(f"Теоретически FP32: {size_fp32_mb:.2f} МБ; FP16: {size_fp16_mb:.2f} МБ")
print(f"Файл .pt: {size_file_mb:.2f} МБ; параметры в RAM: {ram_mb:.2f} МБ")
# Читаем отдельный файл с официальными весами: загрузчик YOLO мог уже привести веса к FP32.
disk_checkpoint = torch.load(pt_path, map_location="cpu", weights_only=False)
checkpoint_model = disk_checkpoint.get("ema")
if checkpoint_model is None:
    checkpoint_model = disk_checkpoint["model"]
dtypes = {}
for value in checkpoint_model.state_dict().values():
    name = str(value.dtype)
    dtypes[name] = dtypes.get(name, 0) + 1
print("Типы тензоров чекпоинта:", dtypes)
print("Типы параметров в памяти:", sorted({str(p.dtype) for p in model.model.parameters()}))
del disk_checkpoint, checkpoint_model
```

```text
Теоретически FP32: 11.10 МБ; FP16: 5.55 МБ
Файл .pt: 5.86 МБ; параметры в RAM: 11.10 МБ
Типы тензоров чекпоинта: {'torch.float16': 500, 'torch.int64': 95}
Типы параметров в памяти: ['torch.float32']
```


## Ячейка 13

#### Ответ: эксперимент 2

По числу параметров до слияния слоёв (fusion) (2 775 520) объём только весов составляет 11,10 МБ в FP32 (4 байта на параметр) и 5,55 МБ в FP16 (2 байта). Файл yolov10n.pt на диске занимает 5,86 МБ. Это на порядок ближе к оценке FP16, чем к FP32, и проверка подтверждает: в файле с весами 500 тензоров имеют тип float16, ещё 95 тензоров имеют тип int64 и относятся к служебным данным. После загрузки картина обратная: параметры в памяти имеют тип float32 и суммарно занимают 11,10 МБ. Код ячейки 8 явно приводит модель к float(), а загрузчик Ultralytics хранимые FP16 веса также поднимает до FP32. На диске модель хранится в половинной точности, а считается в одинарной. Разница между 5,86 МБ файла и теоретическими 5,55 МБ объясняется графом, метаданными и служебными тензорами. Поэтому коэффициенты сжатия в итоговой таблице считаются только между тремя ONNX файлами, где структура одинаковая.

## Ячейка 14

## 4. Базовый инференс FP32

### 4.1. Методика измерения времени

Во всех замерах используем одно RGB-изображение размером 640×640, размер пакета
<code>batch=1</code>, CPU и одинаковое число вычислительных потоков.
Перед замером выполняем разогрев. Отдельно измеряем каждый синхронный вызов
через <code>time.perf_counter()</code>, затем считаем медиану, среднее и
стандартное отклонение (np.std, ddof=0). Медиана меньше чувствительна к выбросам.
В каждой серии выполняем 30 измерений; проведём также несколько повторных серий.

Для сравнения **форматов представления данных** используем одну среду выполнения —
ONNX Runtime. В измеряемый интервал не входят создание сессии, экспорт модели
и подготовка входных данных.
Сессии создаём последовательно и ограничиваем число потоков; между экспериментами
освобождаем их. PyTorch — отдельный справочный результат.

Полный конвейер и прямой прогон должны получать изображения одинакового размера;
иначе разность измеренных времён нельзя использовать для оценки накладных расходов.
Вызовы операций на GPU асинхронны. Для измерения времени на GPU нужны события CUDA
или синхронизация до и после замера. Приведённая ниже функция предназначена для CPU.

## Ячейка 15

```python
def bench(fn, warmup=3, n=30):
    if not isinstance(warmup, int) or warmup < 0 or not isinstance(n, int) or n <= 0:
        raise ValueError("warmup >= 0 и n > 0 должны быть целыми")
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter()-start)
    return float(np.median(times)), float(np.mean(times)), float(np.std(times, ddof=0))
```


## Ячейка 16

### 4.2. Изображение и общий вход

Преобразование letterbox масштабирует изображение с сохранением соотношения сторон
и дополняет его до квадрата полями со значением 114 во всех цветовых каналах. Приводим вход к RGB, float32, диапазону 0…1 и формату
NCHW: размер пакета, число каналов, высота и ширина. OpenCV может работать с BGR при чтении файла,
но PIL в этом коде сразу создаёт RGB; менять каналы не нужно.
Чтобы правила округления совпадали с правилами библиотеки, используем класс
<code>LetterBox</code> из Ultralytics.

## Ячейка 17

```python
import urllib.request
from PIL import Image
from IPython.display import display

LOCAL_IMAGE = ARTIFACT_DIR / "bus.jpg"
if not LOCAL_IMAGE.exists():
    urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", LOCAL_IMAGE)

# Одна и та же fused-модель для прямого прогона и полного конвейера.
model.fuse()
model.model.to(DEVICE).float().eval()
results = model.predict(str(LOCAL_IMAGE), imgsz=IMGSZ, rect=False, device=DEVICE,
                        quantize=32, save=False, verbose=False)
torch.set_num_threads(THREADS)  # Обёртка при первом запуске могла выбрать своё число потоков.
display(Image.fromarray(results[0].plot()[..., ::-1]))  # plot возвращает BGR
print("Обнаружено объектов:", len(results[0].boxes))
```

```text
YOLOv10n summary (fused): 99 layers, 2,299,264 parameters, 0 gradients, 6.8 GFLOPs
```

![cell 17](lab2_files/lab2_cell17_2.png)

```text
Обнаружено объектов: 5
```


## Ячейка 18

```python
from ultralytics.data.augment import LetterBox

def letterbox(img_path, size=640):
    rgb = np.array(Image.open(img_path).convert("RGB"))
    padded = LetterBox(new_shape=(size, size), auto=False, scaleup=True)(image=rgb)
    return padded.astype(np.float32)/255.0

x_np = np.ascontiguousarray(letterbox(LOCAL_IMAGE, IMGSZ).transpose(2, 0, 1)[None])
xt = torch.from_numpy(x_np).to(DEVICE)
assert x_np.shape == (1, 3, IMGSZ, IMGSZ)
print("Вход:", x_np.shape, x_np.dtype, "| RGB")
```

```text
Вход: (1, 3, 640, 640) float32 | RGB
```


## Ячейка 19

### 4.3. Прямой прогон и полный конвейер

**Задание:** измерьте время выполнения в обоих режимах. Для полного конвейера явно заданы
imgsz=640 и rect=False, поэтому он тоже использует квадратный вход.
Запишите форму выходного тензора и установите, содержит ли он плотные предсказания
или уже отобранные рамки. Разница времени может включать ввод-вывод и работу
обёртки; не делайте выводов о точности представления из сравнения этих двух режимов.

## Ячейка 20

```python
model.model.eval()
torch.set_num_threads(THREADS)
def tensor_output(value):
    if isinstance(value, (tuple, list)):
        value = value[0]
    if not isinstance(value, torch.Tensor):
        raise TypeError("Неожиданный выход; проверьте режим головы модели")
    return value.detach().cpu().numpy()

with torch.inference_mode():
    out_fp32_torch = tensor_output(model.model(xt))
print("Форма выхода PyTorch:", out_fp32_torch.shape)

def fp32_forward():
    with torch.inference_mode():
        return model.model(xt)

med, mean, std = bench(fp32_forward)
fp32_torch_ms = med*1e3
print(f"PyTorch, прямой прогон: {med*1e3:.2f} мс; σ={std*1e3:.2f} мс")
full_med, _, _ = bench(lambda: model.predict(
    str(LOCAL_IMAGE), imgsz=IMGSZ, rect=False, device=DEVICE,
    quantize=32, save=False, verbose=False))
print(f"Полный конвейер 640×640: {full_med*1e3:.2f} мс")
```

```text
Форма выхода PyTorch: (1, 84, 8400)
```

```text
PyTorch, прямой прогон: 65.57 мс; σ=0.41 мс
```

```text
Полный конвейер 640×640: 69.45 мс
```


## Ячейка 21

#### Ответ: прямой прогон и полный конвейер (4.3)

Выход прямого прогона имеет форму (1, 84, 8400). Это плотные предсказания до отбора: 84 это 4 координаты рамки плюс оценки 80 классов COCO, а 8400 это позиции ячеек на картах признаков всех масштабов. Набор отобранных рамок вида (B, K, 6) здесь не получается: голова v10Detect в этой версии Ultralytics работает с end2end=False (ячейка 8), поэтому NMS и перевод результата в список детекций выполняет обёртка при вызове predict. По времени прямой прогон занял 65,57 мс, полный конвейер 69,45 мс при том же входе 640×640. Разница около 3,9 мс складывается из чтения файла изображения, letterbox, постобработки с NMS и упаковки результата. Выводы о точности представления данных из этой разницы делать нельзя: сравниваются два режима вызова одной и той же FP32 модели.

## Ячейка 22

### 4.4. ONNX-FP32

## Ячейка 23

```python
def export_copy(destination, **kwargs):
   
    local_checkpoint = Path("yolov10n.pt")
    if local_checkpoint.resolve() != pt_path:
        shutil.copy2(pt_path, local_checkpoint)
    exported = Path(YOLO(str(local_checkpoint)).export(
        format="onnx", imgsz=IMGSZ, batch=1, dynamic=False, simplify=False,
        device=DEVICE, **kwargs))
    destination = ARTIFACT_DIR / destination
    if exported.resolve() != destination.resolve():
        shutil.copy2(exported, destination)
    return destination

fp32_path = export_copy("yolov10n_fp32.onnx", quantize=32)
fp32onnx_size_mb = fp32_path.stat().st_size/1e6
print("ONNX-FP32:", fp32_path, f"| {fp32onnx_size_mb:.2f} МБ")
```

```text
Ultralytics 8.4.244 🚀 Python-3.12.13 torch-2.15.0 CPU (Apple M2)
```

```text
YOLOv10n summary (fused): 99 layers, 2,299,264 parameters, 0 gradients, 6.8 GFLOPs
```

```text

PyTorch: starting from 'yolov10n.pt' with input shape (1, 3, 640, 640) BCHW and output shape(s) (1, 84, 8400) (5.6 MB)
```

```text

ONNX: starting export with onnx 1.23.2 opset 18...
```

```text
ONNX: export success ✅ 0.5s, saved as 'yolov10n.onnx' (9.0 MB)
```

```text

Export complete (0.7s)
Results saved to /Users/yegor/lab2-local/yolov10n.onnx
Predict:         yolo predict task=detect model=yolov10n.onnx imgsz=640
Validate:        yolo val task=detect model=yolov10n.onnx imgsz=640
Visualize:       https://netron.app
```

```text
ONNX-FP32: /Users/yegor/lab2-local/lr2/yolov10n_fp32.onnx | 9.43 МБ
```


## Ячейка 24

```python
import gc

def make_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=options,
                               providers=["CPUExecutionProvider"])

def input_feed(session):
    info = session.get_inputs()[0]
    dtypes = {"tensor(float)": np.float32, "tensor(float16)": np.float16}
    if info.type not in dtypes:
        raise TypeError(f"Неподдерживаемый тип входа: {info.type}")
    return {info.name: x_np.astype(dtypes[info.type], copy=False)}

def measure_onnx(path):
    session = make_session(path)
    feed = input_feed(session)
    print("Тип входа/выхода:", session.get_inputs()[0].type,
          "/", session.get_outputs()[0].type)
    output = session.run(None, feed)[0]
    med, mean, std = bench(lambda: session.run(None, feed))
    del session
    gc.collect()
    print(f"Медиана={med*1e3:.2f} мс, среднее={mean*1e3:.2f} мс, σ={std*1e3:.2f} мс")
    return output, med*1e3

out_fp32_onnx, fp32_ort_ms = measure_onnx(fp32_path)
print("Форма выхода ONNX:", out_fp32_onnx.shape)
if out_fp32_torch.shape == out_fp32_onnx.shape:
    print("Диагностический max |PyTorch−ONNX|:",
          float(np.max(np.abs(out_fp32_torch-out_fp32_onnx))))
    print("Для отобранных детекций порядок строк может отличаться; проверяйте mAP.")
else:
    print("Формы различаются: поэлементное сравнение с PyTorch неприменимо.")
```

```text
Тип входа/выхода: tensor(float) / tensor(float)
```

```text
Медиана=97.42 мс, среднее=97.40 мс, σ=0.18 мс
Форма выхода ONNX: (1, 84, 8400)
Диагностический max |PyTorch−ONNX|: 0.004119873046875
Для отобранных детекций порядок строк может отличаться; проверяйте mAP.
```


## Ячейка 25

## 5. FP16

В формате FP16 для экспоненты и дробной части используется меньше битов, чем в FP32. Это уменьшает диапазон и
точность относительно FP32. При переводе всех весов из FP32 в FP16 их объём уменьшается вдвое.
Размер файла уменьшается лишь приблизительно вдвое. Некоторые операции могут оставаться в FP32.

На GPU с поддержкой FP16 этот формат может ускорять вычисления. Коэффициент ускорения
зависит от архитектуры устройства, использования тензорных ядер (Tensor Cores),
режима FP32 или TF32 и реализации операторов; фиксированное ускорение в два раза
не гарантируется.
При работе на CPU среда выполнения может преобразовывать операции FP16 в FP32.
Поэтому уменьшение файла не гарантирует сокращения времени выполнения
или расхода оперативной памяти.

В используемой версии Ultralytics FP16 задаётся <code>quantize=16</code>.
Флаг <code>half=True</code> также поддерживается, но при его использовании
выдаётся предупреждение об устаревании.
При экспорте на CPU вход и выход могут оставаться FP32; код читает фактический тип
из ONNX-сессии. Качество модели оценивается по результатам валидации.
[Документация экспорта](https://docs.ultralytics.com/modes/export).

## Ячейка 26

```python
fp16_path = export_copy("yolov10n_fp16.onnx", quantize=16)
fp16_size_mb = fp16_path.stat().st_size/1e6
print(f"ONNX-FP16: {fp16_size_mb:.2f} МБ")
```

```text
Ultralytics 8.4.244 🚀 Python-3.12.13 torch-2.15.0 CPU (Apple M2)
```

```text
YOLOv10n summary (fused): 99 layers, 2,299,264 parameters, 0 gradients, 6.8 GFLOPs
```

```text

PyTorch: starting from 'yolov10n.pt' with input shape (1, 3, 640, 640) BCHW and output shape(s) (1, 84, 8400) (5.6 MB)
```

```text

ONNX: starting export with onnx 1.23.2 opset 18...
```

```text
ONNX: converting to FP16...
```

```text
ONNX: export success ✅ 0.4s, saved as 'yolov10n.onnx' (4.5 MB)
```

```text

Export complete (0.5s)
Results saved to /Users/yegor/lab2-local/yolov10n.onnx
Predict:         yolo predict task=detect model=yolov10n.onnx imgsz=640 quantize=16
Validate:        yolo val task=detect model=yolov10n.onnx imgsz=640 quantize=16
Visualize:       https://netron.app
```

```text
ONNX-FP16: 4.77 МБ
```


## Ячейка 27

```python
out_fp16, fp16_ort_ms = measure_onnx(fp16_path)
```

```text
Тип входа/выхода: tensor(float) / tensor(float)
```

```text
Медиана=99.60 мс, среднее=99.59 мс, σ=0.17 мс
```


## Ячейка 28

### Эксперимент 3. Размер, время и выходы FP16

1. Найдите отношение размеров ONNX-FP32/ONNX-FP16; объясните отклонение от 2.
2. Получено ли ускорение? Проверьте его устойчивость в повторных сериях раздела 8.
3. Для сопоставимых выходов вычислите MAE (среднюю абсолютную ошибку),
   максимальную абсолютную ошибку и косинусную близость
   $c=(a\cdot b)/(\|a\|\|b\|)$. Для нулевого вектора косинусная близость не определена.
4. Значения координат могут достигать сотен пикселей, а оценки уверенности лежат
   в диапазоне от 0 до 1. Сравнивайте эти части отдельно: общая косинусная близость
   может скрывать изменения оценок уверенности.

Если выход содержит уже отсортированные рамки, поэлементное сравнение без
сопоставления объектов некорректно. В этом случае используйте mAP раздела 7.

## Ячейка 29

```python
def compare(ref, other, label):
    if ref.shape != other.shape:
        print(label, ": разные формы; используйте mAP.")
        return
   
    if ref.ndim != 3 or ref.shape[1] != 4+len(model.names):
        print(label, ": используйте mAP.")
        return
    for part, selection in [("координаты", slice(0, 4)),
                            ("оценки классов", slice(4, None))]:
        a = ref[:, selection, :].astype(np.float64).ravel()
        b = other[:, selection, :].astype(np.float64).ravel()
        diff = np.abs(a-b)
        denominator = np.linalg.norm(a)*np.linalg.norm(b)
        cosine = float(a@b/denominator) if denominator else float("nan")
        print(f"{label}, {part}: MAE={diff.mean():.6g}, max={diff.max():.6g}, cos={cosine:.8f}")

compare(out_fp32_onnx, out_fp16, "ONNX-FP16 относительно ONNX-FP32")
```

```text
ONNX-FP16 относительно ONNX-FP32, координаты: MAE=0.095783, max=5.88214, cos=0.99999978
ONNX-FP16 относительно ONNX-FP32, оценки классов: MAE=1.66643e-07, max=0.00698394, cos=0.99999772
```


## Ячейка 30

#### Ответы: эксперимент 3 (FP16)

1. Размер. ONNX FP32 занимает 9,43 МБ, ONNX FP16 4,77 МБ, отношение 1,98×. Ровно вдвое файл не уменьшается, потому что кроме весов в нём лежат граф и метаданные, а тип входа и выхода сессии остаётся tensor(float): принимать и отдавать данные модель продолжает в FP32.
2. Время. На CPU ускорения нет: медиана FP16 равна 99,60 мс против 97,42 мс у ONNX FP32, то есть на 2% медленнее. В четырёх повторных сериях раздела 8 медианы FP16 лежат в диапазоне от 99,50 до 99,52 мс при разбросе 0,1%, картина устойчива. Объяснение в том, что ONNX Runtime на CPU часть FP16 операций выполняет через приведение к FP32 (теория раздела 5 это прямо оговаривает), поэтому выигрыш ограничивается только размером файла.
3. Выходы. По координатам MAE равен 0,096, максимальная ошибка 5,88, косинусная близость 0,99999978. По оценкам классов MAE равен 1,7·10⁻⁷, максимум 0,0070, косинус 0,99999772. Выходы от FP32 почти не отличаются. Предсказать по этим числам изменение mAP нельзя: метрика зависит от порогов детектирования и сопоставления рамок с разметкой, а не только от близости тензоров. Фактически mAP50-95 не изменился: 0,6022 в обоих вариантах (раздел 7).
4. Шкалы. Координаты измеряются сотнями пикселей, уверенности лежат в диапазоне от 0 до 1. Если считать ошибку по всему тензору сразу, её определят координаты, и изменения оценок потеряются. Поэтому ячейка 25 сравнивает две части выхода по отдельности. Поэлементное сравнение допустимо, потому что обе модели отдают плотный выход (1, 84, 8400) одинакового смысла.

## Ячейка 31

## 6. Статическое INT8-квантование

INT8 не имеет поля экспоненты: связь целых кодов с вещественными значениями задают
масштабы и нулевые точки. При статическом квантовании параметры активаций фиксируют
по калибровочным данным, параметры весов — по самим весам.
Калибровочная выборка должна отражать условия применения модели. Увеличение числа
изображений само по себе не гарантирует улучшения, если они не похожи на будущие входные данные.

В демонстрации используем **COCO8 train (4 изображения) для калибровки** и
**COCO8 val (4 других изображения) для оценки**. Экспортёр по умолчанию использует
поле val конфигурации для калибровки, поэтому создадим отдельную YAML-конфигурацию,
где val явно указывает на COCO8 train. Метки при выборе диапазонов не используются.
Четырёх кадров достаточно для демонстрации API, но не для надёжных выводов.

В графе с узлами Q/DQ входные и выходные данные часто сохраняют формат
с плавающей точкой, а часть внутренних вычислений выполняется в INT8.
Для чувствительных к снижению точности операций также могут сохраняться вычисления
с плавающей точкой. Если для квантования координат и вероятностей
использовать один слишком большой шаг, небольшие оценки уверенности могут округлиться
до одинаковых значений. Возможность такого округления зависит от выбранных
диапазонов и расположения узлов квантования в графе.

**На CPU также возможно ускорение при использовании INT8**: используются векторные инструкции, в том числе
VNNI, и оптимизированные библиотеки. GPU/NPU также могут поддерживать INT8.
Результат зависит от устройства, реализации операторов и накладных расходов
на квантование и деквантование. Наличие ускорения проверяется экспериментально.
[ONNX Runtime](https://onnxruntime.ai/docs/how-to/quantization.html),
[Intel VNNI](https://edc.intel.com/content/www/us/en/design/platforms/core-processor-series-3-datasheet-volume-1-of-2/002/ai-acceleration-extensions-in-intel-avx2/).

**Динамическое квантование PyTorch** поддерживает не только Linear, но и некоторые
рекуррентные модули, например LSTM. В вызове с набором <code>{torch.nn.Linear}</code> выбираются только слои Linear.
Свёрточные слои Conv2d этим вызовом не квантуются. Если слоёв Linear в модели нет,
такой вызов не выполняет требуемое преобразование свёрточной сети.
[Справочник PyTorch](https://docs.pytorch.org/docs/stable/quantization-support.html).

## Ячейка 32

```python
from torch.ao.quantization import quantize_dynamic

linear_count_now = sum(isinstance(m, torch.nn.Linear) for m in model.model.modules())
qd = quantize_dynamic(model.model, {torch.nn.Linear}, dtype=torch.qint8)
converted = sum(isinstance(m, torch.ao.nn.quantized.dynamic.Linear) for m in qd.modules())
print("Linear до преобразования:", linear_count_now, "| преобразовано:", converted)
print("В этом вызове выбраны только Linear; Conv2d остаются неквантованными.")
del qd
```

```text
Linear до преобразования: 0 | преобразовано: 0
В этом вызове выбраны только Linear; Conv2d остаются неквантованными.
```

```text
/var/folders/lg/x662tzs55wj3rpcv4fry_bsm0000gn/T/ipykernel_12365/1238696883.py:4: DeprecationWarning: torch.ao.quantization is deprecated and will be removed in 2.10. 
For migrations of users: 
1. Eager mode quantization (torch.ao.quantization.quantize, torch.ao.quantization.quantize_dynamic), please migrate to use torchao eager mode quantize_ API instead 
2. FX graph mode quantization (torch.ao.quantization.quantize_fx.prepare_fx,torch.ao.quantization.quantize_fx.convert_fx, please migrate to use torchao pt2e quantization API instead (prepare_pt2e, convert_pt2e) 
3. pt2e quantization has been migrated to torchao (https://github.com/pytorch/ao/tree/main/torchao/quantization/pt2e) 
see https://github.com/pytorch/ao/issues/2259 for more details
  qd = quantize_dynamic(model.model, {torch.nn.Linear}, dtype=torch.qint8)
```


## Ячейка 33

```python
from ultralytics.utils import YAML
import onnx
from collections import Counter
from ultralytics.data.utils import check_det_dataset

dataset = check_det_dataset("coco8.yaml")
train_dir = Path(dataset["train"]).resolve()
val_dir = Path(dataset["val"]).resolve()
image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
train_images = {p.resolve() for p in train_dir.rglob("*") if p.suffix.lower() in image_suffixes}
val_images = {p.resolve() for p in val_dir.rglob("*") if p.suffix.lower() in image_suffixes}
assert train_images and val_images and train_images.isdisjoint(val_images)
calib_yaml = ARTIFACT_DIR / "coco8_calibration.yaml"
eval_yaml = ARTIFACT_DIR / "coco8_evaluation.yaml"
for path, selected_val in [(calib_yaml, train_dir), (eval_yaml, val_dir)]:
    config = {"path": str(Path(dataset["path"]).resolve()),
              "train": str(train_dir), "val": str(selected_val), "names": dataset["names"]}
    YAML.save(path, config)
print("Калибровка:", len(train_images), "| оценка:", len(val_images), "| пересечения нет")
int8_path = export_copy("yolov10n_int8.onnx", quantize=8, data=str(calib_yaml))
int8_size_mb = int8_path.stat().st_size/1e6
graph = onnx.load(str(int8_path))
operators = Counter(node.op_type for node in graph.graph.node)
print(f"ONNX-INT8: {int8_size_mb:.2f} МБ")
print("QuantizeLinear:", operators["QuantizeLinear"],
      "| DequantizeLinear:", operators["DequantizeLinear"])
print("Типы хранимых тензоров:", Counter(onnx.TensorProto.DataType.Name(t.data_type)
                                       for t in graph.graph.initializer))
del graph
```

```text
WARNING ⚠️ Dataset 'coco8.yaml' images not found, missing path '/Users/yegor/datasets/coco8/images/val'
```

```text
Downloading https://ultralytics.com/assets/coco8.zip to '/Users/yegor/datasets/coco8.zip': 1% ──────────── 8.0/432.8KB 15.5KB/s 0.2s<27.4s
```

```text
Downloading https://ultralytics.com/assets/coco8.zip to '/Users/yegor/datasets/coco8.zip': 7% ╸─────────── 32.0/432.8KB 36.4KB/s 0.4s<11.0s
```

```text
Downloading https://ultralytics.com/assets/coco8.zip to '/Users/yegor/datasets/coco8.zip': 18% ━━────────── 80.0/432.8KB 123.2KB/s 0.6s<2.9s
```

```text
Downloading https://ultralytics.com/assets/coco8.zip to '/Users/yegor/datasets/coco8.zip': 92% ━━━━━━━━━━━─ 400.0/432.8KB 2.2MB/s 0.7s<0.0s
```

```text
Downloading https://ultralytics.com/assets/coco8.zip to '/Users/yegor/datasets/coco8.zip': 100% ━━━━━━━━━━━━ 432.8KB 580.4KB/s 0.7s
```

```text
Unzipping /Users/yegor/datasets/coco8.zip to /Users/yegor/datasets/coco8...: 100% ━━━━━━━━━━━━ 25/25 1.7Kfiles/s 0.0s
```

```text
Dataset download success ✅ (2.6s), saved to /Users/yegor/datasets
```

```text
Калибровка: 4 | оценка: 4 | пересечения нет
```

```text
Ultralytics 8.4.244 🚀 Python-3.12.13 torch-2.15.0 CPU (Apple M2)
```

```text
YOLOv10n summary (fused): 99 layers, 2,299,264 parameters, 0 gradients, 6.8 GFLOPs
```

```text

PyTorch: starting from 'yolov10n.pt' with input shape (1, 3, 640, 640) BCHW and output shape(s) (1, 84, 8400) (5.6 MB)
```

```text

ONNX: starting export with onnx 1.23.2 opset 18...
```

```text
ONNX: collecting INT8 calibration images from 'data=/Users/yegor/lab2-local/lr2/coco8_calibration.yaml'
```

```text
val: Fast image access ✅ (ping: 0.0±0.0 ms, read: 1460.3±631.9 MB/s, size: 50.0 KB)
```

```text
val: Scanning /Users/yegor/datasets/coco8/labels/train... 4 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 4/4 2.6Kit/s 0.0s
```

```text
val: New cache created: /Users/yegor/datasets/coco8/labels/train.cache
```

```text
WARNING ⚠️ ONNX: >300 images recommended for INT8 calibration, found 4 images.
```

```text
ONNX: quantizing INT8 with ONNX Runtime...
```

```text
WARNING:root:Please consider to run pre-processing before quantization. Refer to example: https://github.com/microsoft/onnxruntime-inference-examples/blob/main/quantization/image_classification/cpu/ReadMe.md
```

```text
WARNING:root:Please consider pre-processing before quantization. See https://github.com/microsoft/onnxruntime-inference-examples/blob/main/quantization/image_classification/cpu/ReadMe.md
```

```text
ONNX: export success ✅ 1.3s, saved as 'yolov10n_int8.onnx' (2.8 MB)
```

```text

Export complete (1.5s)
Results saved to /Users/yegor/lab2-local/yolov10n_int8.onnx
Predict:         yolo predict task=detect model=yolov10n_int8.onnx imgsz=640
Validate:        yolo val task=detect model=yolov10n_int8.onnx imgsz=640
Visualize:       https://netron.app
```

```text
ONNX-INT8: 2.94 МБ
QuantizeLinear: 151 | DequantizeLinear: 303
Типы хранимых тензоров: Counter({'FLOAT': 316, 'INT8': 303, 'INT32': 152})
```


## Ячейка 34

```python
out_int8, int8_ort_ms = measure_onnx(int8_path)
compare(out_fp32_onnx, out_int8, "ONNX-INT8 относительно ONNX-FP32")
```

```text
Тип входа/выхода: tensor(float) / tensor(float)
```

```text
Медиана=45.63 мс, среднее=45.64 мс, σ=0.09 мс
ONNX-INT8 относительно ONNX-FP32, координаты: MAE=5.36835, max=262.561, cos=0.99886656
ONNX-INT8 относительно ONNX-FP32, оценки классов: MAE=7.31203e-06, max=0.302757, cos=0.99643057
```


## Ячейка 35

### Эксперимент 4. INT8

1. Во сколько раз INT8-файл меньше FP32 и FP16? Какие данные графа не уменьшились в 4 раза?
2. Получено ли ускорение на вашем CPU? Сравните с повторными сериями и объясните ограничения.
3. Если выходы сопоставимы, сравните ошибки координат и оценок уверенности для FP16 и INT8.
   Можно ли по этим ошибкам предсказать изменение mAP однозначно?
4. Почему калибровку и оценку мы проводим на разных изображениях?

## Ячейка 36

#### Ответы: эксперимент 4 (INT8)

1. Размер. Файл ONNX INT8 занимает 2,94 МБ. Это в 3,20 раза меньше FP32 и в 1,62 раза меньше FP16. Вчетверо меньше FP32 не получается из-за структуры графа: из инициализаторов 316 имеют тип FLOAT (не квантованные веса и вещественные параметры квантования), только 303 хранятся как INT8, ещё 152 как INT32. Узлов QuantizeLinear в графе 151, DequantizeLinear 303, то есть заметная часть вычислений по-прежнему идёт в вещественном типе, а вход и выход сессии остаются tensor(float).
2. Время. На этой машине (Apple M2, ONNX Runtime, один поток) ускорение есть и большое: медиана INT8 равна 45,63 мс против 97,42 мс у ONNX FP32, в 2,14 раза быстрее. Четыре повторные серии дали медиану 45,55 мс при разбросе 0,1%, результат устойчив. Переносить цифру на другие CPU нельзя без оговорок: ускорение зависит от наличия быстрых INT8 инструкций и от реализации операторов, плюс есть цена квантования и деквантования на границах графа.
3. Выходы и качество. Ошибки выходов заметно выросли. Координаты: MAE 5,37 пикселя, максимум 262,6, косинусная близость 0,99887. Оценки классов: MAE 7,3·10⁻⁶, максимум 0,303, косинус 0,99643. Для сравнения, у FP16 MAE координат был 0,096. При этом измеренный mAP50-95 на COCO8 val у INT8 оказался выше, чем у FP32: 0,678 против 0,602. Вывод о том, что INT8 улучшает качество, делать нельзя. Оценочная выборка содержит всего 4 изображения и 17 объектов, на таком объёме метрика может качнуться от любого изменения граничных детекций, а оценки уверенности INT8 меняет сильно (максимум 0,303 на плотном выходе). Правдоподобное объяснение роста: часть граничных детекций случайно перескочила через пороги в нужную сторону. Однозначно смену mAP из MAE и максимумов не предсказать, для этого и нужен отдельный замер метрики, в идеале на большой выборке.
4. Разные выборки. Диапазоны активаций при калибровке подбираются под конкретные изображения. Если оценивать модель на тех же картинках, оценка будет завышенной: параметры фактически подогнаны под оценочные данные. Поэтому калибровка идёт по четырём train изображениям COCO8, оценка по четырём другим, val. Отсутствие пересечений проверяет assert в ячейке 28.

## Ячейка 37

## 7. Оценка качества детектора

**IoU** — отношение площади пересечения двух рамок к площади их объединения.
При выбранном пороге IoU предсказания сопоставляют с размеченными объектами того же класса:
один истинный объект не должен засчитываться несколько раз.
TP — верное обнаружение, FP — ложное, FN — пропущенный объект.

$$\mathrm{precision}=\frac{TP}{TP+FP},\qquad
\mathrm{recall}=\frac{TP}{TP+FN}.$$

При изменении порога уверенности получаем кривую precision–recall.
**AP** обобщает значения точности при разных уровнях полноты по правилам выбранного
протокола. В COCO для этого используется интерполяция. **mAP** — среднее значение AP
по оцениваемым классам.
mAP50 использует порог IoU=0,5; mAP50–95 усредняет результаты для десяти порогов от 0,5 до 0,95 с шагом 0,05.
Более строгие пороги требуют точнее локализовать рамку.

В коде метрики имеют шкалу 0…1. Изменение 0,684→0,601 означает снижение на 0,083,
то есть **8,3 процентного пункта** на шкале 0…100, либо примерно 12,1% относительно
исходной величины. Эти способы выражения не следует смешивать.

Проводим валидацию PyTorch-FP32 и **каждого ONNX-файла отдельно**.
Во всех случаях используем CPU, параметры <code>batch=1</code>, <code>imgsz=640</code>
и <code>rect=False</code>, одинаковые пороги уверенности и IoU, без аугментации данных.
ONNX-FP32 служит эталоном при оценке потери качества из-за снижения точности представления данных.
Время в автоматическом журнале val не используется для сравнения скорости:
потоки и служебные операции там задаются обёрткой. В итоговую таблицу поступают
только отдельные контролируемые замеры разделов 4–6.
Малый объём выборки ограничивает возможность переноса выводов на другие данные,
но сам по себе не объясняет любые расхождения:
на фиксированном наборе систематическую разницу нужно исследовать.
COCO8 val — только демонстрация; для исследования нужен независимый набор,
например COCO val2017 из 5000 изображений, не использованный при калибровке.

**Задание:** занесите в таблицу измеренные значения mAP50 и mAP50–95
для всех четырёх вариантов.
[Метрики Ultralytics](https://docs.ultralytics.com/guides/yolo-performance-metrics/).

## Ячейка 38

```python
validation_args = dict(data=str(eval_yaml), imgsz=IMGSZ, batch=1,
                       rect=False, device=DEVICE, quantize=32, augment=False,
                       conf=0.001, iou=0.7, max_det=300,
                       plots=False, verbose=False, workers=0,
                       project=str(ARTIFACT_DIR / "validation"), exist_ok=True)
metrics = {}
for label, path in [("PyTorch FP32", pt_path), ("ONNX FP32", fp32_path),
                    ("ONNX FP16", fp16_path), ("ONNX INT8", int8_path)]:
    evaluated = YOLO(str(path), task="detect")
    result = evaluated.val(**validation_args, name=label.replace(" ", "_"))
    metrics[label] = (float(result.box.map), float(result.box.map50))
    print(label, "| mAP50-95, mAP50:", metrics[label])
    del evaluated, result
    gc.collect()
```

```text
Ultralytics 8.4.244 🚀 Python-3.12.13 torch-2.15.0 CPU (Apple M2)
```

```text
YOLOv10n summary (fused): 99 layers, 2,299,264 parameters, 0 gradients, 6.8 GFLOPs
```

```text
val: Fast image access ✅ (ping: 0.0±0.0 ms, read: 1766.4±898.9 MB/s, size: 54.0 KB)
```

```text
val: Scanning /Users/yegor/datasets/coco8/labels/val... 4 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 4/4 4.2Kit/s 0.0s
```

```text
val: New cache created: /Users/yegor/datasets/coco8/labels/val.cache
```

```text
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 50% ━━━━━━────── 2/4 4.5it/s 0.1s<0.4s
```

```text
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 4/4 15.1it/s 0.3s
```

```text
                   all          4         17      0.901       0.64      0.817      0.602
```

```text
Speed: 0.3ms preprocess, 63.0ms inference, 0.0ms loss, 0.9ms postprocess per image
```

```text
PyTorch FP32 | mAP50-95, mAP50: (0.6021594695244445, 0.816949552098067)
```

```text
Ultralytics 8.4.244 🚀 Python-3.12.13 torch-2.15.0 CPU (Apple M2)
```

```text
Loading /Users/yegor/lab2-local/lr2/yolov10n_fp32.onnx for ONNX Runtime inference...
```

```text
Using ONNX Runtime 1.32.0 with CPUExecutionProvider
```

```text
Setting batch=1 input of shape (1, 3, 640, 640)
```

```text
val: Fast image access ✅ (ping: 0.0±0.0 ms, read: 2089.4±628.5 MB/s, size: 54.0 KB)
```

```text
val: Scanning /Users/yegor/datasets/coco8/labels/val.cache... 4 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 4/4 3.4Mit/s 0.0s
```

```text
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 75% ━━━━━━━━━─── 3/4 7.6it/s 0.1s<0.1s
```

```text
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 4/4 25.3it/s 0.2s
```

```text
                   all          4         17      0.901       0.64      0.817      0.602
```

```text
Speed: 1.1ms preprocess, 32.9ms inference, 0.0ms loss, 2.3ms postprocess per image
```

```text
ONNX FP32 | mAP50-95, mAP50: (0.6021594695244445, 0.816949552098067)
```

```text
Ultralytics 8.4.244 🚀 Python-3.12.13 torch-2.15.0 CPU (Apple M2)
```

```text
Loading /Users/yegor/lab2-local/lr2/yolov10n_fp16.onnx for ONNX Runtime inference...
```

```text
Using ONNX Runtime 1.32.0 with CPUExecutionProvider
```

```text
Setting batch=1 input of shape (1, 3, 640, 640)
```

```text
val: Fast image access ✅ (ping: 0.0±0.0 ms, read: 916.5±453.0 MB/s, size: 54.0 KB)
```

```text
val: Scanning /Users/yegor/datasets/coco8/labels/val.cache... 4 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 4/4 2.1Mit/s 0.0s
```

```text
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 75% ━━━━━━━━━─── 3/4 7.4it/s 0.1s<0.1s
```

```text
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 4/4 23.5it/s 0.2s
```

```text
                   all          4         17      0.569      0.832      0.817      0.602
```

```text
Speed: 0.6ms preprocess, 36.7ms inference, 0.0ms loss, 1.8ms postprocess per image
```

```text
ONNX FP16 | mAP50-95, mAP50: (0.6021558285151823, 0.816949552098067)
```

```text
Ultralytics 8.4.244 🚀 Python-3.12.13 torch-2.15.0 CPU (Apple M2)
```

```text
Loading /Users/yegor/lab2-local/lr2/yolov10n_int8.onnx for ONNX Runtime inference...
```

```text
Using ONNX Runtime 1.32.0 with CPUExecutionProvider
```

```text
Setting batch=1 input of shape (1, 3, 640, 640)
```

```text
val: Fast image access ✅ (ping: 0.0±0.0 ms, read: 2044.0±671.6 MB/s, size: 54.0 KB)
```

```text
val: Scanning /Users/yegor/datasets/coco8/labels/val.cache... 4 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 4/4 3.4Mit/s 0.0s
```

```text
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 75% ━━━━━━━━━─── 3/4 8.0it/s 0.1s<0.1s
```

```text
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 4/4 26.3it/s 0.2s
```

```text
                   all          4         17       0.75      0.766      0.964      0.678
```

```text
Speed: 0.9ms preprocess, 31.0ms inference, 0.0ms loss, 1.8ms postprocess per image
```

```text
ONNX INT8 | mAP50-95, mAP50: (0.6782212850558047, 0.9644416054508677)
```


## Ячейка 39

## 8. Эксперимент 5: собственная методика измерения

Медиана устойчива к отдельным выбросам, среднее учитывает все значения,
стандартное отклонение описывает разброс. Большой разброс требует проверки нагрузки
и условий, а не только увеличения числа повторов.
Для $n$ измерений используем
$\sigma=\sqrt{\frac1n\sum_i(t_i-\bar t)^2}$ (ddof=0).

**TODO 2: реализуйте основную часть функции измерения времени.**
Проверки параметров и формат возвращаемого словаря уже заданы.
Замените две отмеченные строки <code>raise NotImplementedError(...)</code> своим кодом.

1. Выполните <code>warmup</code> вызовов <code>fn()</code> для разогрева,
   затем измерьте длительность каждого из <code>n</code> отдельных вызовов.
   Сохраните длительности в секундах в списке <code>times</code>.
   Разогрев в этот список не включайте.
2. По списку <code>times</code> вычислите медиану, среднее и стандартное отклонение
   в переменных <code>median</code>, <code>mean</code> и <code>std</code>.
   Для стандартного отклонения используйте <code>ddof=0</code>.

**Опора:** методика раздела 4.1; <code>time.perf_counter()</code>,
<code>np.median</code>, <code>np.mean</code> и <code>np.std</code>.
Длительность одного вызова — разность показаний таймера после и до его выполнения.
Организуйте разогрев и измерения в отдельных циклах.

Выполните ячейку с функцией и следующую проверочную ячейку.
Объясните, зачем нужен разогрев и почему медиана может отличаться от среднего.

Сравним функции на одной и той же сессии, чередуя порядок вызовов в четырёх сериях.
Показатель разброса медиан: (максимум−минимум)/медиана.
В приведённой ниже проверке превышение порога 10% служит поводом повторить эксперимент.
Этот учебный критерий не является статистическим тестом или доверительным интервалом. Изменение частоты CPU и фоновой нагрузки может
систематически изменить результаты целой серии. При расхождении не приписывайте разницу реализации функции,
пока не исключены изменения условий.

## Ячейка 40

```python
# TODO 2: реализуйте измерение времени и расчёт статистик.
def benchmark(fn, warmup=3, n=30):
    # Проверки параметров уже готовы.
    if not isinstance(warmup, int) or warmup < 0 or not isinstance(n, int) or n <= 0:
        raise ValueError("warmup >= 0 и n > 0 должны быть целыми")
    times = []
    for _ in range(warmup):
        fn()
    for _ in range(n):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)

    median = float(np.median(times))
    mean = float(np.mean(times))
    std = float(np.std(times, ddof=0))
    return {"median": float(median), "mean": float(mean), "std": float(std)}
```


## Ячейка 41

```python
try:
    calls = []
    test = benchmark(lambda: calls.append(1), warmup=2, n=5)
    assert len(calls) == 7 and set(test) == {"median", "mean", "std"}
    assert all(type(v) is float and np.isfinite(v) and v >= 0 for v in test.values())
    for warmup, n in [(-1, 2), (0, 0)]:
        try:
            benchmark(lambda: None, warmup=warmup, n=n)
        except ValueError:
            pass
        else:
            raise AssertionError("Ожидался ValueError")
    repeat_timings = {}
    for label, path in [("ONNX FP32", fp32_path), ("ONNX FP16", fp16_path),
                        ("ONNX INT8", int8_path)]:
        session = make_session(path)
        feed = input_feed(session)
        fn = lambda: session.run(None, feed)
        series = {"bench": [], "benchmark": []}
        for index in range(4):
            order = ("bench", "benchmark") if index % 2 == 0 else ("benchmark", "bench")
            for name in order:
                value = bench(fn)[0] if name == "bench" else benchmark(fn)["median"]
                series[name].append(value)
        repeat_timings[label] = {}
        for name, values in series.items():
            center = float(np.median(values))
            spread = (max(values)-min(values))/max(center, 1e-12)
            repeat_timings[label][name] = center*1e3
            print(label, name, f"медиана серий={center*1e3:.2f} мс, разброс={spread:.1%}")
            if spread > .10:
                print("Разброс выше 10%: проверьте условия и повторите замер.")
        ratio = abs(np.median(series["bench"])-np.median(series["benchmark"])) / max(
            np.median(series["bench"]), 1e-12)
        print(f"Разница помощников: {ratio:.1%}; объясните её с учётом разброса.")
        del fn, session
        gc.collect()
except NotImplementedError as e:
    print("TODO 2 ещё не выполнен:", e)
```

```text
ONNX FP32 bench медиана серий=97.34 мс, разброс=0.1%
ONNX FP32 benchmark медиана серий=97.29 мс, разброс=0.1%
Разница помощников: 0.0%; объясните её с учётом разброса.
```

```text
ONNX FP16 bench медиана серий=99.50 мс, разброс=0.1%
ONNX FP16 benchmark медиана серий=99.52 мс, разброс=0.1%
Разница помощников: 0.0%; объясните её с учётом разброса.
```

```text
ONNX INT8 bench медиана серий=45.55 мс, разброс=0.1%
ONNX INT8 benchmark медиана серий=45.55 мс, разброс=0.1%
Разница помощников: 0.0%; объясните её с учётом разброса.
```


## Ячейка 42

#### Ответ: эксперимент 5

Разогрев убирает из замеров стоимость первого вызова. Первый прогон платит за инициализацию операторов, выделение рабочих буферов и прогрев кэшей процессора, и без прогрева эта цена попадает в среднее. Медиана нужна как характеристика, устойчивая к выбросам: отдельные паузы от фоновой нагрузки на неё почти не влияют. Среднее, наоборот, учитывает каждый замер, поэтому при асимметричном распределении медиана и среднее расходятся, а стандартное отклонение при ddof=0 показывает ширину распределения. В нашем запуске реализация измерения времени из ячейки 34 совпала с шаблонной функцией `bench`: для FP32 медианы серий равны 97,29 и 97,34 мс, разница 0,0%. Разброс медиан по четырём сериям у всех трёх форматов составил 0,1%, далеко ниже учебного порога 10%, замеры можно считать устойчивыми.

## Ячейка 43

## 9. Итоговая таблица

В таблице ниже приведены результаты первых серий измерения времени из разделов 4–6 и независимо измеренный
mAP каждой модели. Повторные серии раздела 8 используйте для проверки устойчивости;
не подменяйте ими первоначальные значения без объяснения.
В строке PyTorch указан размер файла .pt. Он может содержать веса в формате FP16,
хотя вычисления после загрузки выполняются в FP32. Поэтому размер этого файла
не равен объёму массива весов в формате FP32.

## Ячейка 44

```python
import json
rows = [
    ("PyTorch FP32", size_file_mb, fp32_torch_ms),
    ("ONNX FP32", fp32onnx_size_mb, fp32_ort_ms),
    ("ONNX FP16", fp16_size_mb, fp16_ort_ms),
    ("ONNX INT8", int8_size_mb, int8_ort_ms),
]
print(f"{'Выполнение':<18} | {'Файл, МБ':>9} | {'мс':>9} | {'mAP50-95':>9} | {'mAP50':>8}")
for label, size, duration in rows:
    map95, map50 = metrics[label]
    print(f"{label:<18} | {size:9.2f} | {duration:9.2f} | {map95:9.4f} | {map50:8.4f}")
for label, size in [("ONNX FP16", fp16_size_mb), ("ONNX INT8", int8_size_mb)]:
    drop = metrics["ONNX FP32"][0]-metrics[label][0]
    print(f"{label}: сжатие {fp32onnx_size_mb/size:.2f}×; снижение mAP {drop:+.4f}, "
          f"или {drop*100:+.2f} п.п.")
summary = {"versions": {"python": sys.version, "torch": torch.__version__,
                        "ultralytics": ultralytics.__version__, "onnxruntime": ort.__version__},
           "device": DEVICE, "threads": THREADS, "rows": rows, "metrics": metrics}
(ARTIFACT_DIR / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
```

```text
Выполнение         |  Файл, МБ |        мс |  mAP50-95 |    mAP50
PyTorch FP32       |      5.86 |     65.57 |    0.6022 |   0.8169
ONNX FP32          |      9.43 |     97.42 |    0.6022 |   0.8169
ONNX FP16          |      4.77 |     99.60 |    0.6022 |   0.8169
ONNX INT8          |      2.94 |     45.63 |    0.6782 |   0.9644
ONNX FP16: сжатие 1.98×; снижение mAP +0.0000, или +0.00 п.п.
ONNX INT8: сжатие 3.20×; снижение mAP -0.0761, или -7.61 п.п.
```

```text
842
```


## Ячейка 45

**Выводы сформулируйте по собственным измерениям:**

1. Как изменились размеры ONNX-файлов и почему коэффициенты не обязаны быть ровно 2 и 4?
2. Получено ли ускорение FP16 или INT8? Насколько оно устойчиво между сериями?
3. Как изменился mAP относительно ONNX-FP32? Отделите абсолютную разницу
   и процентные пункты от относительных процентов.
4. Какие ограничения следуют из размера калибровочной и оценочной выборок?
5. Какой формат вы выбрали бы для своего CPU и для устройства с NPU?
   Для NPU укажите, какие дополнительные измерения и проверки совместимости потребуются.

## Ячейка 46

#### Выводы по собственным измерениям

1. Размеры. ONNX FP32 занимает 9,43 МБ, FP16 4,77 МБ (сжатие 1,98×), INT8 2,94 МБ (3,20× к FP32 и 1,62× к FP16). Ровно в 2 и 4 раза файлы не сжимаются, потому что файл это не только веса: внутри остаются описание графа, метаданные и часть данных в FP32. В INT8 графе, например, из инициализаторов только 303 тензора хранятся как INT8, остальные 316 остаются FLOAT. Отдельно про .pt: файл весит 5,86 МБ, хотя теоретический объём весов в FP32 для 2 775 520 параметров равен 11,10 МБ. Причина в том, что файл хранит веса в FP16, а после загрузки модель работает в FP32; после слияния слоёв число параметров снижается до 2 299 264.
2. Скорость. FP16 на этом CPU ускорения не дал: 99,60 мс против 97,42 мс у ONNX FP32, разница около двух процентов в медленную сторону. INT8, наоборот, отработал в 2,14 раза быстрее FP32. Устойчивость замеров высокая: разброс медиан между четырьмя сериями составил 0,1% для каждого формата. Для контекста прямой прогон исходной PyTorch модели занял 65,57 мс, а полный конвейер predict на том же изображении 69,45 мс, то есть на этой машине ONNX FP32 оказался медленнее прямого прогона PyTorch.
3. Качество. mAP50-95 у PyTorch FP32 и ONNX FP32 совпал: 0,6022. FP16 дал 0,6022 с разницей меньше 0,00001, то есть практически ноль. INT8 дал 0,6782, разница с ONNX FP32 равна 0,0761, или 7,61 п.п. Относительный прирост составил бы 12,6%, но процентные пункты и относительные проценты это разные шкалы, в отчёте используем пункты. Рост mAP у INT8 на выборке из 4 изображений считаем шумом, а не свойством формата, потому что ошибки его выходов на порядки больше ошибок FP16.
4. Ограничения. Калибровка выполнена на 4 train изображениях COCO8, оценка на 4 val изображениях с 17 объектами. На таком объёме можно проверить конвейер и получить порядок величин, но надёжных выводов о качестве форматов не построить и на другие данные их не перенести. Для содержательного сравнения нужна большая выборка, например COCO val2017 на 5000 изображений, не участвовавшая в калибровке.
5. Выбор для практики. Для этого CPU при подтверждённом качестве на большой выборке логичен INT8: он одновременно самый маленький и самый быстрый. Без такой проверки ставить его нельзя, потому что маленький val здесь качество не гарантирует. FP16 на CPU смысла не имеет: время то же, что у FP32, mAP то же, выигрыш только в размере файла. Для устройства с NPU одного замера на CPU недостаточно. Нужно проверить, какие операции INT8 и FP16 компилятор NPU поддерживает аппаратно, а какие операции компилятор не поддерживает и они будут выполняться на CPU, сколько занимает компиляция графа, и измерить скорость, потребление энергии и mAP уже на самом устройстве.

## Ячейка 47

## 10. Контрольные вопросы

1. Чем отличаются FP32, FP16 и INT8? Что именно уменьшается при смене формата?
2. Как связаны x, q, scale и zero point? Чем отличаются две схемы эксперимента 1?
3. При каком условии ошибка не превосходит s/2? Что меняет насыщение?
4. Зачем включать ноль в аффинный диапазон? Как обработать постоянный тензор?
5. Чем PTQ отличается от QAT? Почему QAT может уменьшить потерю качества, но не гарантирует улучшения?
6. Что такое репрезентативная калибровочная выборка? Почему для оценки качества
   используют другие данные?
7. Чем per-channel отличается от per-tensor?
8. Почему вызов quantize_dynamic с набором Linear не квантует Conv2d?
9. Когда использование INT8 может ускорить выполнение модели на CPU, GPU или NPU? Какие накладные расходы этому мешают?
10. Почему нельзя подставить mAP PyTorch в строку ONNX без проверки?
11. Почему общая косинусная близость выходов не заменяет оценку детектора?
12. Чем размер файла отличается от объёма весов и объёма памяти, необходимого для выполнения модели?

## Ячейка 48

#### Ответы на контрольные вопросы

1. FP32 хранит число в 32 битах как знак, экспоненту и дробную часть: диапазон до 3,4·10³⁸, относительная погрешность порядка 10⁻⁷. FP16 экономит биты на экспоненте и дробной части, диапазон ужимается до 65504, точность падает примерно до 10⁻³. У INT8 дробной части нет вовсе: это целое число, а смысл ему придают масштаб и нулевая точка. При переходе между форматами прежде всего уменьшаются сами веса и объём данных, которые гоняются по памяти. Промежуточные активации никуда не исчезают, они занимают память при любом формате весов.
2. Формула одна: код равен округлённому отношению значения к масштабу, сдвинутому на нулевую точку, и обрезанному по диапазону типа; обратно значение восстанавливается умножением на масштаб разности кода и нулевой точки. Схемы отличаются выбором параметров. В симметричной нулевая точка равна нулю, масштаб берётся от наибольшего по модулю значения, код минус 128 не используется. В аффинной диапазон растягивается от минимума до максимума с обязательным нулём внутри, масштаб считается от ширины диапазона, а нулевая точка сдвигает сетку.
3. Граница s/2 работает, пока значение не уперлось в край диапазона. Внутри диапазона ошибка это просто половина шага округления. Снаружи начинается насыщение: значение прижимается к крайнему уровню, и ошибка растёт уже не по правилу округления, а по расстоянию до границы.
4. Ноль нужен в диапазоне, чтобы ноль оставался нулём после квантования и восстановления. Это важно для всего, что опирается на точные нули: паддинг на границах карт признаков, отсечённые ReLU активации. Если ноль не попал в сетку, все эти нули превратятся в маленькие ненулевые числа. Постоянный тензор создаёт вторую проблему: минимум равен максимуму, ширина диапазона нулевая, делить на неё нельзя. Включение нуля исправляет постоянный случай, а полностью нулевой тензор обрабатывается отдельно единичным масштабом.
5. PTQ не трогает обучение. Модель уже готова, мы только подбираем масштабы по весам и по прогонам на калибровочных данных. QAT встраивает квантование прямо в обучение, сеть постепенно привыкает жить на грубой сетке уровней и может компенсировать потери. Компенсация не гарантирована: при малом объёме данных или плохой настройке финальная INT8 модель может оказаться хуже простой PTQ версии, а стоит QAT заметно дороже.
6. Калибровочная выборка репрезентативна, когда картинки в ней похожи на те, что модель будет видеть в работе, по освещению, масштабу объектов и прочим условиям. Диапазоны активаций снимаются с этих картинок, поэтому чужие условия дадут чужие диапазоны. Оценка на других данных нужна, чтобы параметры не настраивались по оценочной выборке: иначе измеряется подгонка под конкретные данные, а не качество модели.
7. Per-tensor использует одну пару «масштаб, нулевая точка» на весь тензор. Per-channel назначает свою пару каждому выходному каналу. Канал с маленькими весами в общей схеме получает грубую сетку от самого большого канала, а поканальная схема даёт каждому каналу сетку по его собственному максимуму.
8. Вызов с набором из одного класса Linear переписывает только слои этого класса. Свёрточные слои в наборе отсутствуют, поэтому остаются как были. В нашей модели Linear нет вообще: насчитали 108 Conv2d и ни одного Linear, итог ячейки 27 показывает ноль преобразованных слоёв. Ради интереса: динамическое квантование вообще не про свёртки, свёрточной сети нужен статический путь через экспорт, как в разделе 6.
9. INT8 ускоряет там, где оборудование умеет считать целые числа заметно быстрее вещественных: CPU с инструкциями векторного умножения, GPU с тензорными ядрами INT8, NPU с аппаратной поддержкой INT8. Наша машина как раз из таких, поэтому увидели ускорение в 2,14 раза. Скорость съедают служебные операции: переводы между FP32 и INT8 на входе и выходе графа, перестановки тензоров под удобные ядрам формы, выполнение неподдерживаемых операций на CPU. На маленькой модели эти накладные расходы сравнимы с выигрышем.
10. Потому что строка таблицы описывает конкретный файл в конкретной среде выполнения. У PyTorch и ONNX разные графы после fusion и разная реализация постобработки, совпадений в цифрах заранее никто не обещал. В нашем запуске совпадение случилось, 0,6022 в обеих строках, но это результат отдельного измерения каждой модели по протоколу ячейки 32, а не основание подставлять одно вместо другого.
11. Косинусная близость по всему плотному выходу в основном меряет большие числа, то есть координаты рамок. Детектор же работает иначе: берёт максимум по классам, режет по порогу уверенности, отсекает дублирующиеся рамки через NMS и только потом сравнивается с разметкой по IoU. Маленькое изменение уверенности у порога может убрать или добавить целый объект, а косинус выходного тензора это почти не заметит.
12. Размер файла, объём весов и память выполнения это три разные величины. Файл это то, что лежит на диске: веса плюс описание графа и служебные записи. Объём весов это только числа параметров, умноженные на размер формата; для FP32 нашей модели это 11,10 МБ. Память на этапе выполнения больше обоих: туда ложатся активации каждого слоя, временные буферы операторов и сама среда исполнения. Поэтому файл можно ужать в 3 раза, а рабочее потребление устройства упадёт меньше.

## Ячейка 49

## 11. Дополнительные задания — по выбору

1. Подготовьте более крупную калибровочную выборку, не пересекающуюся с фиксированной
   оценочной. Если берёте COCO128, проверьте пересечение файлов с COCO8:
   происхождение из одного COCO не гарантирует независимости. Сравните качество
   при разном объёме калибровочной выборки на **одной** оценочной выборке.
2. Экспортируйте OpenVINO INT8 с той же калибровкой
   (<code>format="openvino", quantize=8, data=str(calib_yaml)</code>),
   если соответствующие библиотеки уже доступны в вашем окружении. Сравните время при одинаковом устройстве,
   числе потоков, размере пакета и входных данных. Учтите, что среда выполнения также меняется.
3. Исследуйте torch.compile: отдельно измерьте время компиляции и время после прогрева.
4. **Исследовательское задание повышенной сложности:** изучите QAT.
   Выберите поддерживаемый инструментарий, проверьте совместимость операций YOLO,
   подготовьте граф с имитацией квантования и обучите модель на отдельной обучающей
   выборке. Затем преобразуйте модель и проверьте её экспорт. Имитация квантования
   при обучении сама по себе не создаёт готовую модель в формате INT8.
   Это самостоятельный дополнительный проект.
5. Повторите эксперимент с YOLOv10s (small, малая версия; medium — YOLOv10m).
   Сравните версии nano и small при одной методике.

Дополнительные источники:
[квантование ONNX](https://onnxruntime.ai/docs/how-to/quantization.html),
[PyTorch](https://docs.pytorch.org/docs/stable/quantization-support.html),
[Ultralytics export](https://docs.ultralytics.com/modes/export).
