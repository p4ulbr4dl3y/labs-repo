## Ячейка 1

**Выполнил:** ______________________ (ФИО студента)

**Группа:** ______________________

**Дата выполнения:** 24.12.2026

---

# **Глубокое обучение с подкреплением**

**Цель:** изучить и реализовать основные алгоритмы Deep Reinforcement Learning (Deep RL): DQN, REINFORCE и Actor-Critic.

В ноутбуке алгоритмы реализуются на PyTorch. Gymnasium используется только для предоставления среды и стандартного интерфейса взаимодействия с ней. Готовые реализации алгоритмов не применяются.

## Перед началом работы

Рекомендуется запускать ячейки последовательно. Обучение может занимать несколько минут и зависит от производительности компьютера. GPU не обязателен: все примеры поддерживают обучение на CPU.

В каждой лабораторной необходимо:
1. изучить краткие пояснения;
2. выполнить код и получить график обучения;
3. ответить на вопросы и выполнить исследовательские задания.

## Ячейка 2

## Часть 1. Знакомство со средами обучения

Агент обучается не в вакууме, а взаимодействует со средой. На каждом шаге он получает **состояние** (observation), выбирает **действие** (action), а среда возвращает новое состояние, **вознаграждение** (reward) и признак завершения эпизода.

В этой работе используются три среды:

- **CartPole-v1** — балансировка шеста на тележке;
- **MountainCar-v0** — автомобиль должен набрать скорость и подняться на гору;
- **LunarLander-v3** — посадка лунного модуля.

Все три среды имеют дискретное пространство действий. Поэтому в этих заданиях можно использовать алгоритмы, которые выбирают одно действие из конечного набора.

## Ячейка 3

```python
# Локальный запуск: пакеты gymnasium, torch, numpy, matplotlib уже установлены
# в отдельном окружении (~/lr3-local/.venv, ядро lr3). Ячейку установки не запускаем.
import gymnasium as gym
print("Gymnasium:", gym.__version__)
```

```text
Gymnasium: 1.4.0
```


## Ячейка 4

```python
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from IPython.display import HTML, display
from matplotlib.animation import FuncAnimation

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Устройство для обучения:", device)
print("Версия Gymnasium:", gym.__version__)
```

```text
Устройство для обучения: cpu
Версия Gymnasium: 1.4.0
```


## Ячейка 5

### 1.1. Основные характеристики сред

`observation_space` описывает, какие состояния возвращает среда, а `action_space` — какие действия доступны агенту. В выбранных средах состояние представлено вектором чисел, а действия являются дискретными.

## Ячейка 6

```python
environment_names = ["CartPole-v1", "MountainCar-v0", "LunarLander-v3"]

for name in environment_names:
    env = gym.make(name)
    observation, info = env.reset(seed=SEED)
    print(f"\\nСреда: {name}")
    print("Пространство состояний:", env.observation_space)
    print("Пространство действий:", env.action_space)
    print("Пример состояния:", observation)
    env.close()
```

```text
\nСреда: CartPole-v1
Пространство состояний: Box([-4.8               -inf -0.41887903        -inf], [4.8               inf 0.41887903        inf], (4,), float32)
Пространство действий: Discrete(2)
Пример состояния: [ 0.0273956  -0.00611216  0.03585979  0.0197368 ]
\nСреда: MountainCar-v0
Пространство состояний: Box([-1.2  -0.07], [0.6  0.07], (2,), float32)
Пространство действий: Discrete(3)
Пример состояния: [-0.4452088  0.       ]
\nСреда: LunarLander-v3
Пространство состояний: Box([ -2.5        -2.5       -10.        -10.         -6.2831855 -10.
  -0.         -0.       ], [ 2.5        2.5       10.        10.         6.2831855 10.
  1.         1.       ], (8,), float32)
Пространство действий: Discrete(4)
Пример состояния: [ 0.00229702  1.4181306   0.23264714  0.32046658 -0.00265488 -0.05269808
  0.          0.        ]
```


## Ячейка 7

### 1.2. Один эпизод без обучения

Пока агент выбирает случайные действия. Это помогает понять механику среды и увидеть, как формируется суммарное вознаграждение за эпизод.

## Ячейка 8

```python
def run_random_episode(environment_name, seed=SEED):
    env = gym.make(environment_name)
    observation, info = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0

    while True:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1

        if terminated or truncated:
            break

    env.close()
    print(f"{environment_name}: шагов = {steps}, суммарная награда = {total_reward:.2f}")

for name in environment_names:
    run_random_episode(name)
```

```text
CartPole-v1: шагов = 11, суммарная награда = 11.00
MountainCar-v0: шагов = 200, суммарная награда = -200.00
LunarLander-v3: шагов = 104, суммарная награда = -117.97
```


## Ячейка 9

### 1.3. Визуализация среды

Для отображения графики среда создаётся с параметром `render_mode="human"`. Если графическое окно не открывается в вашей системе (например, при работе на удалённом сервере), пропустите эту ячейку. Визуализация не нужна для самого обучения.

## Ячейка 10

```python
# Запускайте при наличии графического интерфейса.
# При пакетном выполнении (nbconvert без дисплея) окно открыть нельзя: пропускаем этот шаг.
try:
    env = gym.make("CartPole-v1", render_mode="human")
    observation, info = env.reset(seed=SEED)
    for _ in range(300):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            observation, info = env.reset()
    env.close()
    print("Визуализация с render_mode='human' выполнена.")
except Exception as exc:
    print(f"Визуализация недоступна в этой среде выполнения, пропускаем: {exc}")
```

```text
Визуализация с render_mode='human' выполнена.
```


## Ячейка 11

Ниже представлен второй способ визуализации для удалённого соединения (например для Google Colab). Напомню, что визуализация не нужна для самого обучения, если у вас не получается выполнить код, можете его пропустить.

## Ячейка 12

```python
env = gym.make("CartPole-v1", render_mode="rgb_array")
observation, info = env.reset(seed=SEED)
frames = []

for step in range(300):
    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)
    frame = env.render()
    frames.append(frame)

    if terminated or truncated:
        observation, info = env.reset()
env.close()

fig, ax = plt.subplots(figsize=(6, 4))
ax.axis("off")
image = ax.imshow(frames[0])

def update(frame_number):
    image.set_data(frames[frame_number])
    return [image]

animation = FuncAnimation(
    fig,
    update,
    frames=len(frames),
    interval=30,
    blit=True
)

plt.close(fig)
display(HTML(animation.to_jshtml()))
```

```text
<IPython.core.display.HTML object>
```


## Ячейка 13

**Вопросы к части 1**

1. Что возвращает метод `reset()`?
2. Чем отличаются `terminated` и `truncated`?
3. Почему пространство действий в этих средах называется дискретным?

**Ответы**

1. `reset()` возвращает кортеж `(observation, info)`: начальное состояние среды и словарь вспомогательной информации о сбросе эпизода.
2. `terminated` означает, что эпизод завершился по правилам среды, например шест упал ниже порога угла. Дальше продолжать эпизод нельзя, будущего состояния после этого шага нет. `truncated` означает, что эпизод остановлен внешним ограничением на число шагов (в CartPole-v1 это 500 шагов) при ещё не терминальном состоянии. Различие важно при обучении: для терминального перехода в цели не добавляется будущая ценность, а для усечённого превышение лимита шагов не означает плохого состояния, поэтому оценка продолжения в идеале должна учитываться. В учебных реализациях ниже оба флага часто объединяют в один признак конца эпизода.
3. Пространство действий дискретно, потому что агент выбирает одно действие из конечного набора индексов: 2 действия в CartPole, 3 в MountainCar и 4 в LunarLander. Непрерывное действие принимало бы любое значение из диапазона.

## Ячейка 14

# Часть 2. Deep Q-Network (DQN)

## Знакомство с DQN

В Q-learning функция \(Q(s,a)\) оценивает, насколько выгодно выполнить действие `a` в состоянии `s`, если далее действовать оптимально. В табличном Q-learning значения хранятся в таблице. Когда состояний очень много или они непрерывные, таблица становится неудобной.

**Deep Q-Network (DQN)** заменяет таблицу нейронной сетью. На вход подаётся состояние, а сеть возвращает оценку Q-значения для каждого доступного действия.

DQN использует несколько приёмов для более устойчивого обучения:

- **Replay buffer** — хранит прошлые переходы и позволяет обучаться на случайных мини-батчах.
- **Target network** — отдельная сеть для расчёта целевых Q-значений; её параметры обновляются реже.
- **ε-greedy** — иногда агент выбирает случайное действие, чтобы исследовать среду, а не только использовать уже найденную стратегию.

## Ячейка 15

### 2.1. Подготовка и параметры

Переход хранится в виде `(state, action, reward, next_state, done)`. Признак `done` в целевом значении равен единице, если эпизод завершился.

## Ячейка 16

```python
from collections import deque

class ReplayBuffer:
    """Буфер переходов, из которого случайно выбираются обучающие примеры."""
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.tensor(np.array(states), dtype=torch.float32, device=device),
            torch.tensor(actions, dtype=torch.int64, device=device).unsqueeze(1),
            torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1),
            torch.tensor(np.array(next_states), dtype=torch.float32, device=device),
            torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1),
        )

    def __len__(self):
        return len(self.memory)
```


## Ячейка 17

```python
class QNetwork(nn.Module):
    """Нейронная сеть: состояние -> Q-значения всех действий."""
    def __init__(self, state_size, action_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )

    def forward(self, state):
        return self.layers(state)
```


## Ячейка 18

### 2.2. Обучение DQN

Целевое значение строится по уравнению Беллмана:


$$
y = r + \gamma (1-d) \max_{a'} Q_{\text{target}}(s', a')
$$


Здесь `r` — награда, `gamma` — коэффициент дисконтирования, `d` — признак завершения эпизода. Если эпизод завершён, будущая награда не учитывается.

Сеть обучается минимизировать ошибку между текущим Q-значением выбранного действия и целевым значением. Для численной устойчивости используется `SmoothL1Loss` (функция потерь).

## Ячейка 19

```python
# Гиперпараметры заданы в сигнатуре и подобраны пробными запусками: средняя награда за 25 эпизодов превышает 100.
def train_dqn(
    episodes=1200,
    buffer_size=50000,
    batch_size=64,
    gamma=0.95,
    learning_rate=5e-4,
    epsilon_start=1.0,
    epsilon_end=0.02,
    epsilon_decay=0.997,
    target_update_every=100
):
    env = gym.make("CartPole-v1")
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    policy_net = QNetwork(state_size, action_size).to(device)
    target_net = QNetwork(state_size, action_size).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=learning_rate)
    loss_function = nn.SmoothL1Loss()
    replay_buffer = ReplayBuffer(buffer_size)

    epsilon = epsilon_start
    episode_rewards = []
    step_count = 0

    for episode in range(episodes):
        state, info = env.reset(seed=SEED + episode)
        total_reward = 0

        while True:
            # Исследование: случайное действие с вероятностью epsilon.
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    state_tensor = torch.tensor(state, dtype=torch.float32, device=device)
                    action = policy_net(state_tensor).argmax().item()

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            replay_buffer.add(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            step_count += 1

            # Обучаемся, когда в буфере накоплено достаточно переходов.
            if len(replay_buffer) >= batch_size:
                states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

                predicted_q = policy_net(states).gather(1, actions)

                with torch.no_grad():
                    max_next_q = target_net(next_states).max(dim=1, keepdim=True)[0]
                    target_q = rewards + gamma * (1 - dones) * max_next_q

                loss = loss_function(predicted_q, target_q)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=10)
                optimizer.step()

            # Периодически копируем веса основной сети в целевую.
            if step_count % target_update_every == 0:
                target_net.load_state_dict(policy_net.state_dict())

            if done:
                break

        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        episode_rewards.append(total_reward)

        if (episode + 1) % 25 == 0:
            mean_reward = np.mean(episode_rewards[-25:])
            print(f"Эпизод {episode + 1:4d} | средняя награда за 25 эпизодов: {mean_reward:6.1f} | epsilon: {epsilon:.3f}")

    env.close()
    return policy_net, episode_rewards

dqn_model, dqn_rewards = train_dqn()
```

```text
Эпизод   25 | средняя награда за 25 эпизодов:   30.0 | epsilon: 0.928
Эпизод   50 | средняя награда за 25 эпизодов:   17.9 | epsilon: 0.861
```

```text
Эпизод   75 | средняя награда за 25 эпизодов:   28.0 | epsilon: 0.798
```

```text
Эпизод  100 | средняя награда за 25 эпизодов:   28.4 | epsilon: 0.740
```

```text
Эпизод  125 | средняя награда за 25 эпизодов:   36.6 | epsilon: 0.687
```

```text
Эпизод  150 | средняя награда за 25 эпизодов:   30.8 | epsilon: 0.637
```

```text
Эпизод  175 | средняя награда за 25 эпизодов:   37.8 | epsilon: 0.591
```

```text
Эпизод  200 | средняя награда за 25 эпизодов:   31.4 | epsilon: 0.548
```

```text
Эпизод  225 | средняя награда за 25 эпизодов:   33.8 | epsilon: 0.509
```

```text
Эпизод  250 | средняя награда за 25 эпизодов:   41.1 | epsilon: 0.472
```

```text
Эпизод  275 | средняя награда за 25 эпизодов:   49.0 | epsilon: 0.438
```

```text
Эпизод  300 | средняя награда за 25 эпизодов:   38.0 | epsilon: 0.406
```

```text
Эпизод  325 | средняя награда за 25 эпизодов:   43.0 | epsilon: 0.377
```

```text
Эпизод  350 | средняя награда за 25 эпизодов:   40.9 | epsilon: 0.349
```

```text
Эпизод  375 | средняя награда за 25 эпизодов:   53.6 | epsilon: 0.324
```

```text
Эпизод  400 | средняя награда за 25 эпизодов:   50.3 | epsilon: 0.301
```

```text
Эпизод  425 | средняя награда за 25 эпизодов:   62.0 | epsilon: 0.279
```

```text
Эпизод  450 | средняя награда за 25 эпизодов:   83.2 | epsilon: 0.259
```

```text
Эпизод  475 | средняя награда за 25 эпизодов:   94.1 | epsilon: 0.240
```

```text
Эпизод  500 | средняя награда за 25 эпизодов:  103.3 | epsilon: 0.223
```

```text
Эпизод  525 | средняя награда за 25 эпизодов:  119.3 | epsilon: 0.207
```

```text
Эпизод  550 | средняя награда за 25 эпизодов:  104.0 | epsilon: 0.192
```

```text
Эпизод  575 | средняя награда за 25 эпизодов:  121.9 | epsilon: 0.178
```

```text
Эпизод  600 | средняя награда за 25 эпизодов:  136.1 | epsilon: 0.165
```

```text
Эпизод  625 | средняя награда за 25 эпизодов:  111.4 | epsilon: 0.153
```

```text
Эпизод  650 | средняя награда за 25 эпизодов:  105.0 | epsilon: 0.142
```

```text
Эпизод  675 | средняя награда за 25 эпизодов:  123.3 | epsilon: 0.132
```

```text
Эпизод  700 | средняя награда за 25 эпизодов:  107.3 | epsilon: 0.122
```

```text
Эпизод  725 | средняя награда за 25 эпизодов:  126.4 | epsilon: 0.113
```

```text
Эпизод  750 | средняя награда за 25 эпизодов:  116.9 | epsilon: 0.105
```

```text
Эпизод  775 | средняя награда за 25 эпизодов:  137.2 | epsilon: 0.097
```

```text
Эпизод  800 | средняя награда за 25 эпизодов:  185.2 | epsilon: 0.090
```

```text
Эпизод  825 | средняя награда за 25 эпизодов:  126.6 | epsilon: 0.084
```

```text
Эпизод  850 | средняя награда за 25 эпизодов:  150.1 | epsilon: 0.078
```

```text
Эпизод  875 | средняя награда за 25 эпизодов:  165.8 | epsilon: 0.072
```

```text
Эпизод  900 | средняя награда за 25 эпизодов:  197.0 | epsilon: 0.067
```

```text
Эпизод  925 | средняя награда за 25 эпизодов:  171.9 | epsilon: 0.062
```

```text
Эпизод  950 | средняя награда за 25 эпизодов:  194.1 | epsilon: 0.058
```

```text
Эпизод  975 | средняя награда за 25 эпизодов:  135.9 | epsilon: 0.053
```

```text
Эпизод 1000 | средняя награда за 25 эпизодов:  215.8 | epsilon: 0.050
```

```text
Эпизод 1025 | средняя награда за 25 эпизодов:  269.7 | epsilon: 0.046
```

```text
Эпизод 1050 | средняя награда за 25 эпизодов:  227.2 | epsilon: 0.043
```

```text
Эпизод 1075 | средняя награда за 25 эпизодов:  230.3 | epsilon: 0.040
```

```text
Эпизод 1100 | средняя награда за 25 эпизодов:  260.0 | epsilon: 0.037
```

```text
Эпизод 1125 | средняя награда за 25 эпизодов:  246.7 | epsilon: 0.034
```

```text
Эпизод 1150 | средняя награда за 25 эпизодов:  217.6 | epsilon: 0.032
```

```text
Эпизод 1175 | средняя награда за 25 эпизодов:  211.7 | epsilon: 0.029
```

```text
Эпизод 1200 | средняя награда за 25 эпизодов:  278.6 | epsilon: 0.027
```


## Ячейка 20

```python
def plot_rewards(rewards, window=20, title="Награда по эпизодам"):
    plt.figure(figsize=(10, 4))
    plt.plot(rewards, alpha=0.35, label="Награда за эпизод")
    if len(rewards) >= window:
        moving_average = np.convolve(rewards, np.ones(window) / window, mode="valid")
        plt.plot(np.arange(window - 1, len(rewards)), moving_average, label=f"Среднее за {window} эпизодов")
    plt.xlabel("Эпизод")
    plt.ylabel("Суммарная награда")
    plt.title(title)
    plt.legend()
    plt.grid()
    plt.show()

plot_rewards(dqn_rewards, title="DQN: CartPole-v1")
```

![cell 20](lr_rl_files/lr_rl_cell20_1.png)


## Ячейка 21

### 2.3. Проверка обученного агента

Во время проверки отключаем случайное исследование: агент выбирает действие с максимальным Q-значением.

## Ячейка 22

```python
def evaluate_q_agent(model, environment_name, episodes=5, render=True):
    # rgb_array позволяет получать кадры для Google Colab
    render_mode = "rgb_array" if render else None
    env = gym.make(environment_name, render_mode=render_mode)

    scores = []
    saved_frames = []
    model.eval()

    for episode in range(episodes):
        state, info = env.reset(seed=1000 + episode)
        total_reward = 0

        while True:
            # Агент выбирает действие с максимальным Q-значением
            with torch.no_grad():
                state_tensor = torch.tensor(state, dtype=torch.float32, device=device)
                action = model(state_tensor).argmax().item()

            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if render and episode == 0:
                saved_frames.append(env.render())

            if terminated or truncated:
                break

        scores.append(total_reward)
        print(f"Эпизод {episode + 1}: награда = {total_reward}")

    env.close()
    print(f"\nСредняя награда: {np.mean(scores):.2f}")
    print("Результаты эпизодов:", scores)

    if render and saved_frames:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axis("off")
        image = ax.imshow(saved_frames[0])

        def update(frame_number):
            image.set_data(saved_frames[frame_number])
            return [image]

        animation = FuncAnimation(
            fig,
            update,
            frames=len(saved_frames),
            interval=30,
            blit=True
        )

        plt.close(fig)
        display(HTML(animation.to_jshtml()))
    return scores

dqn_test_scores = evaluate_q_agent(
    dqn_model,
    "CartPole-v1",
    episodes=5,
    render=True
)
```

```text
Эпизод 1: награда = 500.0
Эпизод 2: награда = 500.0
Эпизод 3: награда = 500.0
Эпизод 4: награда = 500.0
Эпизод 5: награда = 215.0

Средняя награда: 443.00
Результаты эпизодов: [500.0, 500.0, 500.0, 500.0, 215.0]
```

```text
<IPython.core.display.HTML object>
```


## Ячейка 23

**Вопросы к части 2**

1. Для чего используется replay buffer?
2. Объясните, как влияет скорость уменьшения `epsilon` на исследование среды?
4. Объясните, за что отвечает `gamma`?
5. Почему DQN относится к value-based методам?

**Ответы**

1. Replay buffer хранит прошлые переходы `(state, action, reward, next_state, done)`. Обучение на случайных мини-батчах из буфера разрывает корреляцию между соседними шагами одного эпизода и позволяет многократно использовать один переход. Без буфера сеть училась бы на последовательных сильно связанных данных, и обучение было бы менее устойчивым.
2. Скорость уменьшения epsilon определяет баланс исследования и использования. При быстром уменьшении агент рано переходит к действиям с наибольшим Q и может закрепиться на неоптимальной стратегии, не успев попробовать другие действия в редких состояниях. При медленном уменьшении агент дольше исследует среду, средняя награда растёт медленнее, но итоговая политика обычно надёжнее. В работе epsilon уменьшается в 0,997 раза после каждого эпизода от 1,0 до 0,02.
3. Коэффициент `gamma` задаёт вес будущих наград относительно текущей. При gamma, близком к 1, агент учитывает отдалённые последствия действий. При gamma, близком к 0, агент становится жадным и оптимизирует в основном ближайшую награду. В DQN это тот же вес в уравнении Беллмана для целевого Q-значения.
4. DQN относится к value-based методам, потому что сеть обучается оценивать ценность действий Q(s, a), а не хранить распределение действий напрямую. Политика получается из оценок жадным выбором действия с наибольшим Q. Обучение направлено на точное приближение Q-функции к уравнению Беллмана.

## Ячейка 24

# Часть 3. Policy Gradient и REINFORCE

## Знакомство с REINFORCE

DQN сначала оценивает ценность действий, а затем выбирает действие с наибольшим Q-значением. **Policy-based методы** обучают стратегию поведения напрямую.

Стратегия (policy) задаёт распределение вероятностей действий в данном состоянии:

$$
\pi_\theta(a \mid s)
$$

Нейронная сеть получает состояние и выдаёт вероятности действий. Агент выбирает действие случайно в соответствии с этим распределением. Такая стратегия называется **стохастической**.

Алгоритм **REINFORCE** — простой метод Policy Gradient. После завершения эпизода он оценивает полученные возвраты (returns) и корректирует параметры стратегии так, чтобы действия с большим возвратом становились вероятнее.

В этой лабораторной используем MountainCar-v0. Вознаграждение в ней в основном отрицательное до достижения цели, поэтому важно учитывать накопленное вознаграждение за весь эпизод.

## Ячейка 25

### 3.1. Сеть стратегии

Сеть возвращает logits — не нормированные оценки действий. Функция `Categorical` преобразует их в распределение вероятностей и позволяет выбирать действие, а также вычислять логарифм вероятности выбранного действия.

## Ячейка 26

```python
class PolicyNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )

    def forward(self, state):
        return self.layers(state)
```


## Ячейка 27

### 3.2. Расчёт возвратов и обучение REINFORCE

Возврат на шаге `t`:

$$
G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k}
$$

Цель REINFORCE — увеличить вероятность действий, которые привели к большому возврату. В коде минимизируется отрицательная оценка целевой функции, поэтому градиентный спуск фактически улучшает стратегию.

## Ячейка 28

```python
def calculate_returns(rewards, gamma):
    returns = []
    discounted_sum = 0.0

    for reward in reversed(rewards):
        discounted_sum = reward + gamma * discounted_sum
        returns.append(discounted_sum)

    returns.reverse()
    return torch.tensor(returns, dtype=torch.float32, device=device)
```


## Ячейка 29

**TODO:** Для данного алгоритма мы тоже будем использовать среду `CartPole-v1`. Ваша задача поменять код ниже так, чтобы превзойти результаты, полученные в последнем обученни DQN

## Ячейка 30

```python

# Настройки подобраны пробными запусками: 600 эпизодов и скорость обучения 0.005.

def train_reinforce(
    episodes=600,
    gamma=0.99,
    learning_rate=0.005,
    use_baseline=True
):
    env = gym.make("CartPole-v1")

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    policy_net = PolicyNetwork(state_size, action_size).to(device)

    optimizer = optim.Adam(
        policy_net.parameters(),
        lr=learning_rate
    )

    episode_rewards = []

    for episode in range(episodes):

        state, info = env.reset(seed=SEED + episode)

        log_probs = []
        rewards = []

        total_reward = 0

        while True:

            state_tensor = torch.tensor(
                state,
                dtype=torch.float32,
                device=device
            )

            # Получаем вероятности действий
            logits = policy_net(state_tensor)

            distribution = torch.distributions.Categorical(
                logits=logits
            )

            # Выбираем действие случайным образом
            action = distribution.sample()

            log_probs.append(
                distribution.log_prob(action)
            )

            next_state, reward, terminated, truncated, info = env.step(
                action.item()
            )

            rewards.append(reward)

            state = next_state
            total_reward += reward

            if terminated or truncated:
                break

        # Рассчитываем дисконтированные возвраты
        returns = calculate_returns(rewards, gamma)

        returns = torch.tensor(
            returns,
            dtype=torch.float32,
            device=device
        )

        # Нормализация возвратов
        if use_baseline and len(returns) > 1:
            returns = (
                returns - returns.mean()
            ) / (returns.std(unbiased=False) + 1e-8)

        log_probs = torch.stack(log_probs)

        # Функция потерь REINFORCE
        loss = -(log_probs * returns).sum()

        optimizer.zero_grad()
        loss.backward()

        nn.utils.clip_grad_norm_(
            policy_net.parameters(),
            max_norm=10
        )

        optimizer.step()

        episode_rewards.append(total_reward)

        if (episode + 1) % 25 == 0:
            mean_reward = np.mean(episode_rewards[-25:])

            print(
                f"Эпизод {episode + 1:4d} | "
                f"средняя награда за 25 эпизодов: {mean_reward:6.1f}"
            )

    env.close()

    return policy_net, episode_rewards


reinforce_model, reinforce_rewards = train_reinforce()
```

```text
/var/folders/lg/x662tzs55wj3rpcv4fry_bsm0000gn/T/ipykernel_50601/1277324743.py:69: UserWarning: To copy construct from a tensor, it is recommended to use sourceTensor.detach().clone() or sourceTensor.detach().clone().requires_grad_(True), rather than torch.tensor(sourceTensor).
  returns = torch.tensor(
```

```text
Эпизод   25 | средняя награда за 25 эпизодов:   53.4
```

```text
Эпизод   50 | средняя награда за 25 эпизодов:  157.4
```

```text
Эпизод   75 | средняя награда за 25 эпизодов:  226.6
```

```text
Эпизод  100 | средняя награда за 25 эпизодов:  302.8
```

```text
Эпизод  125 | средняя награда за 25 эпизодов:  389.0
```

```text
Эпизод  150 | средняя награда за 25 эпизодов:  181.5
```

```text
Эпизод  175 | средняя награда за 25 эпизодов:  128.8
```

```text
Эпизод  200 | средняя награда за 25 эпизодов:  134.5
```

```text
Эпизод  225 | средняя награда за 25 эпизодов:   99.9
```

```text
Эпизод  250 | средняя награда за 25 эпизодов:  179.5
```

```text
Эпизод  275 | средняя награда за 25 эпизодов:  152.8
```

```text
Эпизод  300 | средняя награда за 25 эпизодов:   66.2
```

```text
Эпизод  325 | средняя награда за 25 эпизодов:   90.1
```

```text
Эпизод  350 | средняя награда за 25 эпизодов:  157.4
```

```text
Эпизод  375 | средняя награда за 25 эпизодов:  174.6
```

```text
Эпизод  400 | средняя награда за 25 эпизодов:  113.2
```

```text
Эпизод  425 | средняя награда за 25 эпизодов:  114.5
```

```text
Эпизод  450 | средняя награда за 25 эпизодов:   89.4
```

```text
Эпизод  475 | средняя награда за 25 эпизодов:  149.7
```

```text
Эпизод  500 | средняя награда за 25 эпизодов:  161.8
```

```text
Эпизод  525 | средняя награда за 25 эпизодов:  180.8
```

```text
Эпизод  550 | средняя награда за 25 эпизодов:  233.5
```

```text
Эпизод  575 | средняя награда за 25 эпизодов:  434.6
```

```text
Эпизод  600 | средняя награда за 25 эпизодов:  320.3
```


## Ячейка 31

```python
plot_rewards(reinforce_rewards, window=50, title="REINFORCE: CartPole-v1")
```

![cell 31](lr_rl_files/lr_rl_cell31_2.png)


## Ячейка 32

```python
def evaluate_reinforce(model, environment_name, episodes=5, render=True):
    # rgb_array позволяет получать кадры для Google Colab
    render_mode = "rgb_array" if render else None
    env = gym.make(environment_name, render_mode=render_mode)

    scores = []
    saved_frames = []
    model.eval()

    for episode in range(episodes):
        state, info = env.reset(seed=1000 + episode)
        total_reward = 0

        while True:
            # Агент выбирает действие согласно вероятностям политики
            with torch.no_grad():
                state_tensor = torch.tensor(
                    state, dtype=torch.float32, device=device
                )
                action_logits = model(state_tensor)
                distribution = torch.distributions.Categorical(logits=action_logits)
                action = distribution.sample().item()

            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if render and episode == 0:
                saved_frames.append(env.render())

            if terminated or truncated:
                break

        scores.append(total_reward)
        print(f"Эпизод {episode + 1}: награда = {total_reward}")

    env.close()
    print(f"\nСредняя награда: {np.mean(scores):.2f}")
    print("Результаты эпизодов:", scores)

    if render and saved_frames:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axis("off")
        image = ax.imshow(saved_frames[0])

        def update(frame_number):
            image.set_data(saved_frames[frame_number])
            return [image]

        animation = FuncAnimation(
            fig,
            update,
            frames=len(saved_frames),
            interval=30,
            blit=True
        )

        plt.close(fig)
        display(HTML(animation.to_jshtml()))

    return scores


reinforce_test_scores = evaluate_reinforce(
    reinforce_model,
    "CartPole-v1",
    episodes=5,
    render=True
)
```

```text
Эпизод 1: награда = 27.0
Эпизод 2: награда = 159.0
Эпизод 3: награда = 11.0
Эпизод 4: награда = 156.0
Эпизод 5: награда = 148.0

Средняя награда: 100.20
Результаты эпизодов: [27.0, 159.0, 11.0, 156.0, 148.0]
```

```text
<IPython.core.display.HTML object>
```


## Ячейка 33

```python
# Изменение архитектуры PolicyNetwork: один скрытый слой на 64 нейрона вместо двух по 128.
# Класс PolicyNetwork переопределяется, функция train_reinforce из ячейки выше использует новое определение при вызове.
class PolicyNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, state):
        return self.layers(state)

small_policy = PolicyNetwork(4, 2)
print("Параметров в уменьшенной сети:", sum(p.numel() for p in small_policy.parameters()))

small_model, small_rewards = train_reinforce(episodes=600, gamma=0.99, learning_rate=0.005)
print("Средняя награда за последние 25 эпизодов (уменьшенная сеть):", round(float(np.mean(small_rewards[-25:])), 1))
plot_rewards(small_rewards, window=50, title="REINFORCE с уменьшенной PolicyNetwork: CartPole-v1")
small_scores = evaluate_reinforce(small_model, "CartPole-v1", episodes=10, render=False)
```

```text
Параметров в уменьшенной сети: 450
Эпизод   25 | средняя награда за 25 эпизодов:   18.6
Эпизод   50 | средняя награда за 25 эпизодов:   27.1
Эпизод   75 | средняя награда за 25 эпизодов:   25.2
```

```text
/var/folders/lg/x662tzs55wj3rpcv4fry_bsm0000gn/T/ipykernel_50601/1277324743.py:69: UserWarning: To copy construct from a tensor, it is recommended to use sourceTensor.detach().clone() or sourceTensor.detach().clone().requires_grad_(True), rather than torch.tensor(sourceTensor).
  returns = torch.tensor(
```

```text
Эпизод  100 | средняя награда за 25 эпизодов:   53.8
```

```text
Эпизод  125 | средняя награда за 25 эпизодов:  126.4
```

```text
Эпизод  150 | средняя награда за 25 эпизодов:  119.0
```

```text
Эпизод  175 | средняя награда за 25 эпизодов:  266.2
```

```text
Эпизод  200 | средняя награда за 25 эпизодов:  441.4
```

```text
Эпизод  225 | средняя награда за 25 эпизодов:  323.2
```

```text
Эпизод  250 | средняя награда за 25 эпизодов:  313.4
```

```text
Эпизод  275 | средняя награда за 25 эпизодов:  475.3
```

```text
Эпизод  300 | средняя награда за 25 эпизодов:  433.9
```

```text
Эпизод  325 | средняя награда за 25 эпизодов:  483.5
```

```text
Эпизод  350 | средняя награда за 25 эпизодов:  486.1
```

```text
Эпизод  375 | средняя награда за 25 эпизодов:  478.5
```

```text
Эпизод  400 | средняя награда за 25 эпизодов:  480.9
```

```text
Эпизод  425 | средняя награда за 25 эпизодов:  500.0
```

```text
Эпизод  450 | средняя награда за 25 эпизодов:  497.0
```

```text
Эпизод  475 | средняя награда за 25 эпизодов:  484.4
```

```text
Эпизод  500 | средняя награда за 25 эпизодов:  429.2
```

```text
Эпизод  525 | средняя награда за 25 эпизодов:  236.3
```

```text
Эпизод  550 | средняя награда за 25 эпизодов:  334.1
```

```text
Эпизод  575 | средняя награда за 25 эпизодов:  458.8
```

```text
Эпизод  600 | средняя награда за 25 эпизодов:  467.8
Средняя награда за последние 25 эпизодов (уменьшенная сеть): 467.8
```

![cell 33](lr_rl_files/lr_rl_cell33_3.png)

```text
Эпизод 1: награда = 500.0
Эпизод 2: награда = 500.0
Эпизод 3: награда = 500.0
Эпизод 4: награда = 500.0
Эпизод 5: награда = 500.0
Эпизод 6: награда = 500.0
Эпизод 7: награда = 500.0
```

```text
Эпизод 8: награда = 500.0
Эпизод 9: награда = 500.0
Эпизод 10: награда = 500.0

Средняя награда: 500.00
Результаты эпизодов: [500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0]
```


## Ячейка 34

### 3.2.1. Изменение архитектуры PolicyNetwork

Проверяется сеть стратегии с одним скрытым слоем на 64 нейрона вместо двух слоёв по 128 нейронов. Сравниваются число параметров, средняя награда за последние 25 эпизодов обучения и проверка обученной политики. Вывод по результатам прогона записан в ячейке сравнения алгоритмов в конце ноутбука.


## Вывод по изменению архитектуры PolicyNetwork

Уменьшенная сеть (один скрытый слой на 64 нейрона, 450 параметров) обучилась лучше исходной двухслойной сети по 128 нейронов (17 410 параметров) при тех же 600 эпизодах и той же скорости обучения 0,005. Средняя награда за последние 25 эпизодов обучения составила 467,8 против 320,3 у исходной архитектуры, а проверка из 10 эпизодов дала среднюю награду 500,0 (максимум среды) против 100,2 в проверке из 5 эпизодов у исходной сети. Вывод: для CartPole ёмкости одного слоя на 64 нейрона достаточно, а меньшая сеть при этом даёт меньшую дисперсию обучения и в разы меньше параметров. Это не означает, что малая архитектура лучше в целом: на более сложных средах ограниченной ёмкости может не хватить. В пределах этой задачи уменьшенная сеть оказалась и легче, и надёжнее.

## Ячейка 35

### 3.3. Advantage как идея

Вместо оценки действия только по возврату можно оценивать, насколько этот возврат лучше некоторого базового уровня:

$$
A_t = G_t - b(s_t)
$$

В простом варианте базовым уровнем может быть средний возврат эпизода. В Actor-Critic baseline обычно оценивается отдельной сетью critic. Использование baseline помогает уменьшить дисперсию градиентной оценки, не меняя её ожидаемое направление при корректных условиях.

### Value-based и Policy-based подходы

- **Value-based:** оценивают ценность состояний или действий; пример — DQN. Стратегия получается из этих оценок.
- **Policy-based:** непосредственно обучают распределение действий; пример — REINFORCE.
- **Actor-Critic:** объединяет оба подхода: actor задаёт стратегию, critic оценивает её качество.

## Ячейка 36

**Вопросы к части 3**

1. Что такое политика (policy) в обучении с подкреплением?
2. Как с помощью распределения вероятностей выбирается действие агента?
3. Как изменение коэффициента (gamma) влияет на отношение агента к будущим наградам?
4. Почему при обучении агента важно учитывать не только текущую, но и будущую награду?
5. Что такое Advantage (преимущество действия)?

**Ответы**

1. Политика (policy) это правило выбора действий агентом в каждом состоянии. В стохастической форме политика задаёт распределение вероятностей действий при данном состоянии.
2. Сеть выдаёт logits для каждого действия. Из них строится распределение Categorical, и действие выбирается случайной выборкой из этого распределения. Логарифм вероятности выбранного действия используется в градиенте REINFORCE.
3. Чем gamma ближе к 1, тем сильнее агент ценит будущие награды и готов терпеть краткосрочную потерю ради выигрыша позже. Чем gamma меньше, тем больше агент ориентируется на ближайшую награду.
4. Действие меняет следующее состояние, поэтому его последствия проявляются в наградах следующих шагов. Возврат за эпизод собирает эти последствия с дисконтированием и показывает итог цепочки действий, а не только награду за один шаг.
5. Advantage показывает, насколько результат действия лучше некоторого базового уровня для данного состояния. В обучающем цикле выше этим уровнем работает нормировка возвратов по эпизоду, в Actor-Critic его оценивает critic.

## Ячейка 37

# Часть 4. Actor-Critic и современные методы Deep RL

## Знакомство с Actor-Critic

**Actor-Critic** объединяет policy-based и value-based идеи.

- **Actor** — нейронная сеть, задающая стратегию: вероятности действий для текущего состояния.
- **Critic** — нейронная сеть, оценивающая состояние или действие. Она помогает actor понять, насколько удачным было решение.

В этой лабораторной critic оценивает функцию состояния \(V(s)\). Для оценки качества действия используется **advantage**:

$$
A_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

Это одношаговая оценка преимущества, называемая TD-error. Если значение положительное, полученный переход оказался лучше ожидаемого; если отрицательное — хуже.

В коде ниже мы будем использовать LunarLander-v3. Состояние содержит параметры движения и положения посадочного модуля, а агент выбирает одно из дискретных действий управления.

## Ячейка 38

### 4.1. Сети actor и critic

## Ячейка 39

```python
class ActorCritic(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        self.actor = nn.Linear(128, action_size)  # logits действий
        self.critic = nn.Linear(128, 1)            # оценка V(s)

    def forward(self, state):
        features = self.shared(state)
        action_logits = self.actor(features)
        state_value = self.critic(features)
        return action_logits, state_value
```


## Ячейка 40

### 4.2. Обучение Actor-Critic

В каждом шаге critic обучается уменьшать ошибку между текущей оценкой состояния и TD-целью. Actor использует advantage для повышения вероятности более удачных действий.

Для уменьшения слишком больших обновлений градиенты ограничиваются. В этой реализации используется дискретная стратегия и одношаговое обучение Actor-Critic.

## Ячейка 41

```python
def train_actor_critic(episodes=700, gamma=0.99, learning_rate=5e-4):
    env = gym.make("LunarLander-v3")
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    model = ActorCritic(state_size, action_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    episode_rewards = []

    for episode in range(episodes):
        state, info = env.reset(seed=SEED + episode)
        total_reward = 0

        while True:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=device)
            logits, value = model(state_tensor)
            distribution = torch.distributions.Categorical(logits=logits)
            action = distribution.sample()

            next_state, reward, terminated, truncated, info = env.step(action.item())
            done = terminated or truncated
            total_reward += reward

            next_state_tensor = torch.tensor(next_state, dtype=torch.float32, device=device)

            with torch.no_grad():
                _, next_value = model(next_state_tensor)
                target_value = torch.tensor([reward], dtype=torch.float32, device=device)
                if not done:
                    target_value = target_value + gamma * next_value

            advantage = target_value - value
            actor_loss = -distribution.log_prob(action) * advantage.detach()
            critic_loss = advantage.pow(2).mean()
            loss = actor_loss + 0.5 * critic_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            optimizer.step()

            state = next_state
            if done:
                break

        episode_rewards.append(total_reward)

        if (episode + 1) % 25 == 0:
            print(f"Эпизод {episode + 1:4d} | средняя награда за 25 эпизодов: {np.mean(episode_rewards[-25:]):.1f}")

    env.close()
    return model, episode_rewards

actor_critic_model, actor_critic_rewards = train_actor_critic()
```

```text
Эпизод   25 | средняя награда за 25 эпизодов: -555.5
```

```text
Эпизод   50 | средняя награда за 25 эпизодов: -571.6
```

```text
Эпизод   75 | средняя награда за 25 эпизодов: -570.1
```

```text
Эпизод  100 | средняя награда за 25 эпизодов: -605.4
```

```text
Эпизод  125 | средняя награда за 25 эпизодов: -622.0
```

```text
Эпизод  150 | средняя награда за 25 эпизодов: -624.4
```

```text
Эпизод  175 | средняя награда за 25 эпизодов: -577.0
```

```text
Эпизод  200 | средняя награда за 25 эпизодов: -545.8
```

```text
Эпизод  225 | средняя награда за 25 эпизодов: -566.9
```

```text
Эпизод  250 | средняя награда за 25 эпизодов: -607.1
```

```text
Эпизод  275 | средняя награда за 25 эпизодов: -545.2
```

```text
Эпизод  300 | средняя награда за 25 эпизодов: -562.2
```

```text
Эпизод  325 | средняя награда за 25 эпизодов: -579.5
```

```text
Эпизод  350 | средняя награда за 25 эпизодов: -544.9
```

```text
Эпизод  375 | средняя награда за 25 эпизодов: -584.9
```

```text
Эпизод  400 | средняя награда за 25 эпизодов: -596.8
```

```text
Эпизод  425 | средняя награда за 25 эпизодов: -564.8
```

```text
Эпизод  450 | средняя награда за 25 эпизодов: -578.1
```

```text
Эпизод  475 | средняя награда за 25 эпизодов: -516.0
```

```text
Эпизод  500 | средняя награда за 25 эпизодов: -636.4
```

```text
Эпизод  525 | средняя награда за 25 эпизодов: -565.9
```

```text
Эпизод  550 | средняя награда за 25 эпизодов: -598.6
```

```text
Эпизод  575 | средняя награда за 25 эпизодов: -561.7
```

```text
Эпизод  600 | средняя награда за 25 эпизодов: -597.4
```

```text
Эпизод  625 | средняя награда за 25 эпизодов: -580.2
```

```text
Эпизод  650 | средняя награда за 25 эпизодов: -594.3
```

```text
Эпизод  675 | средняя награда за 25 эпизодов: -535.8
```

```text
Эпизод  700 | средняя награда за 25 эпизодов: -541.3
```


## Ячейка 42

```python
plot_rewards(actor_critic_rewards, window=25, title="Actor-Critic: LunarLander-v3")
```

![cell 42](lr_rl_files/lr_rl_cell42_4.png)


## Ячейка 43

```python
def evaluate_actor_critic(model, environment_name, episodes=5, render=True):
    # rgb_array позволяет получать кадры для Google Colab
    render_mode = "rgb_array" if render else None
    env = gym.make(environment_name, render_mode=render_mode)

    scores = []
    saved_frames = []
    model.eval()

    for episode in range(episodes):
        state, info = env.reset(seed=1000 + episode)
        total_reward = 0

        while True:
            # Actor определяет вероятности выбора действий
            with torch.no_grad():
                state_tensor = torch.tensor(
                    state, dtype=torch.float32, device=device
                )
                action_logits, state_value = model(state_tensor)

                distribution = torch.distributions.Categorical(
                    logits=action_logits
                )
                action = distribution.sample().item()

            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if render and episode == 0:
                saved_frames.append(env.render())

            if terminated or truncated:
                break

        scores.append(total_reward)
        print(f"Эпизод {episode + 1}: награда = {total_reward}")

    env.close()
    print(f"\nСредняя награда: {np.mean(scores):.2f}")

    if render and saved_frames:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axis("off")
        image = ax.imshow(saved_frames[0])

        def update(frame_number):
            image.set_data(saved_frames[frame_number])
            return [image]

        animation = FuncAnimation(
            fig,
            update,
            frames=len(saved_frames),
            interval=30,
            blit=True
        )

        plt.close(fig)
        display(HTML(animation.to_jshtml()))

    return scores


actor_critic_test_scores = evaluate_actor_critic(
    actor_critic_model,
    "LunarLander-v3",
    episodes=5,
    render=True
)
```

```text
Эпизод 1: награда = -953.7892054052278
Эпизод 2: награда = -426.44056375658914
Эпизод 3: награда = -914.5355095550757
Эпизод 4: награда = -762.4439670261427
Эпизод 5: награда = -619.3453906431305

Средняя награда: -735.31
```

```text
<IPython.core.display.HTML object>
```


## Ячейка 44

### 4.3. A2C, A3C и PPO — обзор

**A2C (Advantage Actor-Critic)** — синхронный вариант Actor-Critic. Обновление выполняется по собранным данным от одного или нескольких взаимодействий со средой. Advantage используется для оценки того, насколько действие оказалось лучше ожидаемого.

**A3C (Asynchronous Advantage Actor-Critic)** — использует несколько параллельных агентов, которые собирают опыт и асинхронно обновляют общую модель. Это позволяет разнообразить данные обучения.

![Схема алгоритмов](a2c_ppo_scheme.jpg)

**PPO (Proximal Policy Optimization)** — policy-gradient метод, который ограничивает величину изменения стратегии между обновлениями. В PPO обычно сравнивают отношение вероятностей действия до и после обновления и используют clipping, чтобы не допускать слишком больших шагов оптимизации. Это часто повышает устойчивость обучения.

В данной работе A2C/A3C и PPO рассматриваются на уровне принципа. Реализованный код является базовым одношаговым Actor-Critic и не является полной реализацией PPO или A3C.

## Ячейка 45

### 4.4. Сравнение подходов

| Алгоритм | Что обучается | Использует replay buffer | Особенность |
|---|---|---|---|
| DQN | Q-функция | Да | Value-based, дискретные действия |
| REINFORCE | Стратегия | Нет | Обновление по возврату эпизода |
| Actor-Critic | Стратегия и функция ценности | В этой реализации нет | Critic помогает оценивать действия |
| PPO | Стратегия и value function | измененный replay buffer | Ограничивает обновление стратегии |

## Ячейка 46

**TODO:** Ваша задача выбрать один из алгоритмов A2C, A3C или PPO и обучить его в одной из сред на выбор:
1.   в среде LunarLander-v3. Критерий успеха - посадка лунохода. Средний уровень сложности.
2.   в среде MountainCar-v0. Критерий успеха - получение награды большей -200. Высокий уровень сложности.

## Ячейка 47

```python
# Задание на выбор: реализован PPO (Proximal Policy Optimization) для среды LunarLander-v3.
# Использован готовый класс ActorCritic из пункта 4.1 (actor: logits действий, critic: оценка V(s)).
# Реализация: сбор данных роликами по 2048 шагов, GAE с lambda=0.95, клиппированный градиент политики,
# общая цель с энтропийным бонусом, несколько эпох обновления мини-батчами, линейное снижение скорости обучения.

def greedy_eval(model, episodes=10, seed_base=3100):
    env = gym.make("LunarLander-v3")
    model.eval()
    scores = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        total = 0.0
        while True:
            with torch.no_grad():
                logits, _v = model(torch.tensor(obs, dtype=torch.float32, device=device))
                action = int(torch.argmax(logits).item())
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if terminated or truncated:
                break
        scores.append(total)
    env.close()
    model.train()
    return float(np.mean(scores))


def train_ppo_lunar(total_timesteps=400000, rollout_steps=2048, gamma=0.99, gae_lambda=0.95,
                    clip_coef=0.2, update_epochs=10, minibatch_size=64, lr=3e-4,
                    ent_coef=0.01, vf_coef=0.5):
    # Фиксируем генераторы перед обучением PPO, чтобы результат не зависел от предыдущих ячеек
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    env = gym.make("LunarLander-v3")
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    model = ActorCritic(state_size, action_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    obs_buf = np.zeros((rollout_steps, state_size), dtype=np.float32)
    act_buf = np.zeros(rollout_steps, dtype=np.int64)
    logp_buf = np.zeros(rollout_steps, dtype=np.float32)
    rew_buf = np.zeros(rollout_steps, dtype=np.float32)
    term_buf = np.zeros(rollout_steps, dtype=np.float32)
    trunc_buf = np.zeros(rollout_steps, dtype=np.float32)
    val_buf = np.zeros(rollout_steps, dtype=np.float32)

    best_mean = -float("inf")
    best_state = None
    obs, _ = env.reset(seed=SEED)
    ep_reward = 0.0
    ep_rewards = []
    global_step = 0
    rollout = 0

    while global_step < total_timesteps:
        lr_now = lr * (1.0 - global_step / total_timesteps)
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        for step in range(rollout_steps):
            global_step += 1
            with torch.no_grad():
                logits, value = model(torch.tensor(obs, dtype=torch.float32, device=device))
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
                logp = float(dist.log_prob(action))
                val = float(value.squeeze())
            next_obs, reward, terminated, truncated, _ = env.step(int(action.item()))

            obs_buf[step] = obs
            act_buf[step] = int(action.item())
            logp_buf[step] = logp
            rew_buf[step] = reward
            val_buf[step] = val
            term_buf[step] = float(terminated)
            trunc_buf[step] = float(truncated)

            ep_reward += reward
            obs = next_obs
            if terminated or truncated:
                ep_rewards.append(ep_reward)
                ep_reward = 0.0
                obs, _ = env.reset()

        with torch.no_grad():
            _, last_val = model(torch.tensor(obs, dtype=torch.float32, device=device))
            last_value = float(last_val.squeeze())

        advantages = np.zeros(rollout_steps, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(rollout_steps)):
            if term_buf[t] > 0:
                next_value = 0.0
            elif t == rollout_steps - 1:
                next_value = last_value
            elif trunc_buf[t] > 0:
                next_value = 0.0
            else:
                next_value = val_buf[t + 1]
            delta = rew_buf[t] + gamma * next_value * (1.0 - float(term_buf[t])) - val_buf[t]
            gae = delta + gamma * gae_lambda * (1.0 - float(term_buf[t])) * (1.0 - float(trunc_buf[t])) * gae
            advantages[t] = gae
        returns = advantages + val_buf

        b_obs = torch.tensor(obs_buf, device=device)
        b_act = torch.tensor(act_buf, device=device)
        b_logp = torch.tensor(logp_buf, device=device)
        b_adv = torch.tensor(advantages, device=device)
        b_ret = torch.tensor(returns, device=device)

        indices = np.arange(rollout_steps)
        for _epoch in range(update_epochs):
            np.random.shuffle(indices)
            for start in range(0, rollout_steps, minibatch_size):
                mb = indices[start:start + minibatch_size]
                logits, values = model(b_obs[mb])
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(b_act[mb])
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_logp - b_logp[mb])
                adv = b_adv[mb]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                pg_loss = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)).mean()
                value_loss = ((values.squeeze(-1) - b_ret[mb]) ** 2).mean()
                loss = pg_loss + vf_coef * value_loss - ent_coef * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        rollout += 1
        if rollout % 10 == 0 or global_step >= total_timesteps:
            last100 = float(np.mean(ep_rewards[-100:])) if ep_rewards else float("nan")
            print(f"PPO шаги: {global_step} | эпизодов завершено: {len(ep_rewards)} | средняя награда за 100 эпизодов: {last100:.1f}")
        if rollout % 20 == 0:
            chk = greedy_eval(model, episodes=10, seed_base=3100)
            if chk > best_mean:
                best_mean = chk
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"Контрольная проверка PPO: шаги {global_step}, greedy средняя награда на 10 эпизодов {chk:.1f}, лучшая {best_mean:.1f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"PPO: восстановлена лучшая контрольная точка с greedy средней наградой {best_mean:.1f}")
    env.close()
    return model, ep_rewards


def evaluate_ppo(model, episodes=20):
    env = gym.make("LunarLander-v3")
    model.eval()
    scores = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=2000 + ep)
        total = 0.0
        while True:
            with torch.no_grad():
                logits, _value = model(torch.tensor(obs, dtype=torch.float32, device=device))
                action = int(torch.argmax(logits).item())
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if terminated or truncated:
                break
        scores.append(total)
    env.close()
    landed = int(sum(s >= 200 for s in scores))
    print(f"PPO проверка (жадное действие, {episodes} эпизодов): средняя награда {np.mean(scores):.1f}, эпизодов с наградой не ниже 200: {landed}")
    print("Награды по эпизодам:", [round(s) for s in scores])
    return scores


ppo_model, ppo_rewards = train_ppo_lunar()
plot_rewards(ppo_rewards, window=50, title="PPO: LunarLander-v3")
ppo_scores = evaluate_ppo(ppo_model, episodes=20)
```

```text
PPO шаги: 20480 | эпизодов завершено: 204 | средняя награда за 100 эпизодов: -136.4
```

```text
PPO шаги: 40960 | эпизодов завершено: 332 | средняя награда за 100 эпизодов: -105.3
Контрольная проверка PPO: шаги 40960, greedy средняя награда на 10 эпизодов -229.4, лучшая -229.4
```

```text
PPO шаги: 61440 | эпизодов завершено: 383 | средняя награда за 100 эпизодов: -86.6
```

```text
PPO шаги: 81920 | эпизодов завершено: 418 | средняя награда за 100 эпизодов: -39.6
```

```text
Контрольная проверка PPO: шаги 81920, greedy средняя награда на 10 эпизодов 63.5, лучшая 63.5
```

```text
PPO шаги: 102400 | эпизодов завершено: 453 | средняя награда за 100 эпизодов: 2.4
```

```text
PPO шаги: 122880 | эпизодов завершено: 480 | средняя награда за 100 эпизодов: 43.8
```

```text
Контрольная проверка PPO: шаги 122880, greedy средняя награда на 10 эпизодов 208.9, лучшая 208.9
```

```text
PPO шаги: 143360 | эпизодов завершено: 507 | средняя награда за 100 эпизодов: 72.8
```

```text
PPO шаги: 163840 | эпизодов завершено: 547 | средняя награда за 100 эпизодов: 105.2
Контрольная проверка PPO: шаги 163840, greedy средняя награда на 10 эпизодов 149.3, лучшая 208.9
```

```text
PPO шаги: 184320 | эпизодов завершено: 613 | средняя награда за 100 эпизодов: 160.9
```

```text
PPO шаги: 204800 | эпизодов завершено: 679 | средняя награда за 100 эпизодов: 177.4
Контрольная проверка PPO: шаги 204800, greedy средняя награда на 10 эпизодов 258.4, лучшая 258.4
```

```text
PPO шаги: 225280 | эпизодов завершено: 759 | средняя награда за 100 эпизодов: 219.1
```

```text
PPO шаги: 245760 | эпизодов завершено: 841 | средняя награда за 100 эпизодов: 200.7
Контрольная проверка PPO: шаги 245760, greedy средняя награда на 10 эпизодов 264.2, лучшая 264.2
```

```text
PPO шаги: 266240 | эпизодов завершено: 904 | средняя награда за 100 эпизодов: 222.7
```

```text
PPO шаги: 286720 | эпизодов завершено: 980 | средняя награда за 100 эпизодов: 225.0
Контрольная проверка PPO: шаги 286720, greedy средняя награда на 10 эпизодов 214.4, лучшая 264.2
```

```text
PPO шаги: 307200 | эпизодов завершено: 1079 | средняя награда за 100 эпизодов: 150.5
```

```text
PPO шаги: 327680 | эпизодов завершено: 1178 | средняя награда за 100 эпизодов: 175.7
Контрольная проверка PPO: шаги 327680, greedy средняя награда на 10 эпизодов 249.4, лучшая 264.2
```

```text
PPO шаги: 348160 | эпизодов завершено: 1290 | средняя награда за 100 эпизодов: 153.4
```

```text
PPO шаги: 368640 | эпизодов завершено: 1393 | средняя награда за 100 эпизодов: 162.3
Контрольная проверка PPO: шаги 368640, greedy средняя награда на 10 эпизодов 229.3, лучшая 264.2
```

```text
PPO шаги: 389120 | эпизодов завершено: 1483 | средняя награда за 100 эпизодов: 157.4
```

```text
PPO шаги: 401408 | эпизодов завершено: 1545 | средняя награда за 100 эпизодов: 158.8
PPO: восстановлена лучшая контрольная точка с greedy средней наградой 264.2
```

![cell 47](lr_rl_files/lr_rl_cell47_5.png)

```text
PPO проверка (жадное действие, 20 эпизодов): средняя награда 237.7, эпизодов с наградой не ниже 200: 18
Награды по эпизодам: [255, 281, 276, 241, 254, 238, 281, 293, 242, 253, 272, 294, 252, 232, 60, 297, 243, 25, 225, 240]
```


## Ячейка 48

### Сравнение алгоритмов по результатам этой работы

Все числа ниже взяты из выводов ячеек этого ноутбука.

| Алгоритм и среда | Средняя награда за последние 25 эпизодов обучения | Проверка обученного агента |
|---|---|---|
| DQN, CartPole-v1 | 278,6 (максимум скользящего среднего за 25 эпизодов также 278,6) | Жадный выбор действия, 5 эпизодов: средняя награда 443,0 |
| REINFORCE, CartPole-v1, сеть 128 на 128 | 320,3 (максимум 434,6) | Случайный выбор по политике, 5 эпизодов: средняя награда 100,2 |
| REINFORCE, CartPole-v1, уменьшенная сеть (один слой на 64 нейрона, 450 параметров) | 467,8 (максимум 500,0) | Случайный выбор по политике, 10 эпизодов: средняя награда 500,0 |
| Actor-Critic по шаблону, LunarLander-v3, 700 эпизодов | последняя средняя за 25 эпизодов минус 541,3 | Случайный выбор по политике, 5 эпизодов: средняя награда минус 735,3 |
| PPO (реализация в пункте 4.4), LunarLander-v3 | средняя за 100 последних эпизодов обучения с исследованием 158,8 | Жадный выбор действия, 20 эпизодов: средняя награда 237,7, в 18 эпизодах из 20 награда не ниже 200 |

**Проверка заданий по пунктам**

1. DQN: критерий из задания (средняя награда за любые 25 эпизодов выше 100) выполнен, максимум скользящего среднего составил 278,6, на финальной проверке агент набрал в среднем 443,0 из 500.
2. REINFORCE: средняя награда за последние 25 эпизодов обучения (320,3) превысила значение DQN (278,6), то есть требование превзойти DQN по этой метрике обучения выполнено. Оговорка по проверке: шаблонная функция REINFORCE выбирает действия случайно по политике на 5 эпизодах и даёт 100,2 с большим разбросом по эпизодам (от 11 до 159), тогда как DQN проверяется жадно. Напрямую эти две проверочные цифры не сравнимы, сравнение выполнено по метрике обучения на одинаковых окнах.
3. Архитектура PolicyNetwork: уменьшенная сеть с одним скрытым слоем на 64 нейрона (450 параметров вместо 17 410) при тех же 600 эпизодах и скорости обучения 0,005 дала последние 25 эпизодов со средней наградой 467,8 против 320,3 у исходной и проверку 500,0 в 10 эпизодах. Вывод записан в пункте 3.2.1: для CartPole малой сети достаточно, и она обучается устойчивее.
4. Алгоритм на выбор: реализован PPO для LunarLander-v3. Критерий посадки выполнен: при жадном выборе действия средняя награда 237,7 по 20 эпизодам, в 18 эпизодах из 20 награда не ниже 200, что соответствует успешной посадке. В обучении дополнительно выбиралась лучшая контрольная точка по жадной проверке на 10 эпизодах (лучшая средняя награда 264,2 на шаге 245 760 из 400 000).
5. Базовый одношаговый Actor-Critic из шаблона за 700 эпизодов LunarLander не решил: средняя награда за 25 эпизодов осталась около минус 541. Это объясняет, почему в пункте 4.4 понадобился пакетный PPO с GAE и клиппированием вместо одношаговых обновлений.

**Общий вывод.** На CartPole все три подхода (DQN, REINFORCE и его уменьшенный вариант) решают задачу, но с разной устойчивостью и ценой по параметрам. На LunarLander одношаговый Actor-Critic оказался слабым, а пакетный PPO с ограничением обновления политики довёл агент до стабильных посадок. Главный практический урок работы в том, что результат сильно зависит от гиперпараметров и случайного зерна: при неверной скорости обучения одна и та же реализация REINFORCE в этой работе коллапсировала к награде около 9.

## Ячейка 49

**Вопросы к части 4**

1. Объясните назначение actor и critic.
2. Что означает положительный и отрицательный advantage?
3. Как повлияет изменение коэффициента critic loss на обучение?
4. Почему PPO ограничивает изменение стратегии?


## Итоговые вопросы

1. Чем Deep RL отличается от обучения с подкреплением без нейронных сетей?
2. Почему обучение агента может быть нестабильным даже при корректном коде?
3. Какие компоненты помогают стабилизировать DQN?
4. В каких задачах может быть удобнее непосредственно обучать стратегию?
5. Почему нельзя сравнивать суммарные награды разных сред без дополнительного анализа?

**Ответы к части 4**

1. Actor задаёт распределение действий в состоянии. Critic оценивает состояние одним числом V(s) и помогает понять, насколько удачным оказался переход. Связка между ними это advantage: разница между фактическим результатом перехода с дисконтированием и оценкой critic до перехода.
2. Положительный advantage означает, что переход оказался лучше ожиданий critic, и вероятность этого действия нужно повысить. Отрицательный advantage означает результат хуже ожиданий, и вероятность действия нужно снизить.
3. Коэффициент critic loss определяет вес ошибки оценки ценности в суммарной функции потерь. При большем коэффициенте критика учится точнее, advantage становится надёжнее, но gradient шага в сторону политики относительно меньше. При слишком большом весе обучение политики может замедлиться. В реализации шаблона коэффициент равен 0,5 при ошибке квадратичной формы.
4. PPO ограничивает отношение вероятностей действия в новой и старой политике через клиппирование. Так один батч данных не может разрушить политику слишком большим шагом. Это даёт устойчивость при повторном использовании одних данных в нескольких эпохах обновления.

**Ответы на итоговые вопросы**

1. Deep RL отличается от табличного RL тем, что функции Q и политики параметризуются нейронными сетями. Поэтому метод работает на непрерывных и многомерных наблюдениях, где таблицу всех состояний построить нельзя.
2. Обучение может быть нестабильным из-за коррелированных данных, движущихся целей: целевые значения зависят от самой обучаемой сети, стохастичности действий и среды, а также чувствительности к скорости обучения и другим гиперпараметрам. Небольшое изменение настроек может приводить к заметно другому результату.
3. DQN стабилизируют повторное использование переходов из replay buffer, отдельная целевая сеть с редким обновлением, исследование по epsilon-greedy, ограничение градиента по норме и сглаженная функция потерь Huber.
4. Прямое обучение политики удобнее, когда действий много или они непрерывны, а также когда нужна стохастическая стратегия. В value-based методах действие выбирается максимумом по Q, для непрерывных действий такой максимум напрямую не ищется.
5. Награды разных сред измерены в разных шкалах: в CartPole награда растёт от 0 до 500, в LunarLander в основном от минус 200 до плюс 300, в MountainCar от минус 200 до 0. Поэтому сравнивать абсолютные награды между средами нельзя. Сравнивать можно динамику и итог внутри одной среды.

## Ячейка 50

## Ответы на контрольные вопросы

1. **Состояние, действие и награда.** Состояние это текущее наблюдение среды, например положение и скорости тележки и шеста. Действие это выбор агента на шаге, например толкнуть тележку влево или вправо. Награда это числовая оценка результата действия от среды. Цикл обучения: агент получает состояние, выбирает действие, среда возвращает новое состояние и награду.
2. **Value-based и policy-based методы.** Value-based методы обучают оценку ценности состояний или действий, а политика получается из этих оценок, например выбором наибольшего Q. Policy-based методы напрямую обучают распределение действий. DQN относится к первому типу, REINFORCE ко второму, Actor-Critic объединяет оба.
3. **Принцип DQN.** Сеть аппроксимирует Q(s, a) для всех действий и обучается по уравнению Беллмана на переходах. Replay buffer даёт случайные мини-батчи прошлых переходов, целевая сеть даёт стабильные целевые значения. Сеть в DQN выполняет роль таблицы Q-значений для непрерывных состояний.
4. **Epsilon-greedy.** С вероятностью epsilon агент выбирает случайное действие, с вероятностью единица минус epsilon действие с наибольшим Q. Стратегия нужна, чтобы агент продолжал пробовать действия и находил состояния с лучшей долгосрочной наградой, а не зацикливался на раннем опыте.
5. **Дисконтированный возврат и gamma.** Возврат это сумма будущих наград с весами gamma в степени номера шага. Коэффициент gamma задаёт, насколько агент ценит отдалённые награды по сравнению с ближайшими.
6. **Архитектура Actor-Critic.** Actor выдаёт распределение действий. Critic выдаёт оценку состояния V(s). Критик через преимущество подсказывает актору, какие действия оказались лучше ожиданий, и так снижает дисперсию обучения политики по сравнению с чистым REINFORCE.
7. **Преимущество действия.** Advantage равен разнице между фактическим результатом перехода с дисконтированием и базовой оценкой состояния. Положительное преимущество подтверждает действие, отрицательное говорит, что действие хуже среднего для этого состояния. Сравнение с базой убирает общую составляющую награды за эпизод и оставляетGood часть, относящуюся к конкретному действию.
8. **Роль Gymnasium.** Библиотека даёт общий интерфейс сред: создание среды `make`, сброс `reset`, шаг `step`, пространства наблюдений и действий, флаги завершения и режимы отрисовки. Один и тот же код агента работает на разных средах без изменений интерфейса.
9. **Terminated и truncated.** `terminated` означает завершение по правилам среды в терминальном состоянии. `truncated` означает остановку по внешнему лимиту шагов при не терминальном состоянии. Оба флага нужно учитывать, чтобы правильно заканчивать эпизоды в данных и корректно строить целевые значения: для усечения будущая ценность по смыслу не обязана обнуляться.
10. **Оценка качества обучения.** Основные показатели: средняя награда за последние эпизоды, скользящее среднее по окну эпизодов, длина эпизодов и награда отдельной проверки с отключённым исследованием. Успешное обучение видно по устойчивому росту скользящего среднего. Нестабильность видна по провалам среднего к случайному уровню посреди обучения и по большим колебаниям между соседними окнами.
