# NeuroTrain

NeuroTrain is a minimal framework to learn deep learning internals step by step. It's purposely made without any external machine learning library.


## Requirements

- Python 3.10+

Install dependencies:

```bash
pip install -r requirements.txt
```

Optional editable install:

```bash
pip install -e .
```

## Run Tests

Run the full unit test suite from the project root:

```bash
python -m pytest -q
```

Run a single test file:

```bash
python -m pytest Tests/test_optimizers.py -q
```

## Quick Start

Example: tiny regression training with MLP + autograd.

```python
import numpy as np

from Core.activation import relu
from Core.layer import Linear
from Core.loss import mse_loss
from Core.model import NeuralNetwork
from Core.optimizer import SGD
from Core.tensor import Tensor
from Data.dataset import Dataset, train_val_split
from Evaluation.eval import eval
from Train.train import Trainer

# Fake data: y = 2*x0 - x1
x_np = np.random.randn(200, 2)
y_np = (2.0 * x_np[:, :1] - x_np[:, 1:2])

x = Tensor(x_np)
y = Tensor(y_np)
dataset = Dataset(x, y)

train_ds, val_ds = train_val_split(dataset, val_ratio=0.2)

model = NeuralNetwork([Linear(2, 8)]).add(relu).add(Linear(8, 1))
optimizer = SGD(model.parameters(), lr=0.01)
trainer = Trainer(model=model, loss_fn=mse_loss, optimizer=optimizer)

history = trainer.train(
    train_dataset=train_ds,
    val_dataset=val_ds,
    epochs=20,
    batch_size=16,
)

print(history[-1])

metrics = eval(model=model, dataset=val_ds, metrics=["mse", "rmse", "mae", "r2"])
print(metrics)
```

## Load A CSV File

```python
from Data.dataset import load_csv, train_val_split

dataset = load_csv("train.csv", skip_header=True, id_columns=0)   # the last column is the target
train_ds, val_ds = train_val_split(dataset)

# Text features become numbers: pass the categories, so that each text keeps the same one.
test_ds = load_csv("test.csv", skip_header=True, id_columns=0, target_columns=None, categories=dataset.categories)
```

## Follow A Training Run

```python
history = trainer.train(
    train_dataset=train_ds,
    val_dataset=val_ds,
    epochs=100,
    early_stopping=True,
    patience=10,
    history_path="history.json",      # loss of every epoch
    best_model_path="best.json",      # best model so far
)

trainer.save_checkpoint("checkpoint.json")  # weights, optimizer and history
trainer.load_checkpoint("checkpoint.json")  # then call train() again to continue
```

To follow the score of a game instead of the loss, pass `score_fn=my_score, monitor="score", mode="max"`, where `my_score(model)` returns a number.

Add `final_lr=0.0001` to lower the learning rate smoothly until the last epoch.

In a hand-written loop, such as reinforcement learning, use the pieces directly:

```python
from Core.loss import huber_loss
from Core.optimizer import clip_grad_norm, cosine_decay
from Core.tensor import no_grad
from Train.tracking import EarlyStopping, save_history

with no_grad():                                # faster when only playing
    action = model(state).numpy().argmax()

loss = huber_loss(target, prediction)          # one huge error cannot upset the network
loss.backward()
clip_grad_norm(model.parameters(), 1.0)        # between backward() and step()
optimizer.step()
optimizer.lr = cosine_decay(game, games, start=0.001, end=0.0001)
```

## Images And Sequences

```python
from Core.activation import relu, softmax
from Core.convolution import Conv2D, Flatten, MaxPool2D
from Core.layer import Linear
from Core.model import NeuralNetwork
from Core.recurrent import GRU

# Images of shape (samples, channels, height, width), here 1 x 8 x 8
cnn = NeuralNetwork([Conv2D(1, 4, kernel_size=3)]).add(relu)
cnn.add(MaxPool2D(2)).add(Flatten()).add(Linear(4 * 3 * 3, 2)).add(softmax)

# Sequences of shape (samples, time, features), here 3 features
rnn = NeuralNetwork([GRU(3, 16), Linear(16, 1)])
```

`GRU.step(x, memory)` reads one step at a time, to play a game live.

## Evolution

A genetic algorithm trains a population of networks with nothing but a score for each one, such as the points won in a game:

```python
from Evolution.genetic import GeneticAlgorithm

evolution = GeneticAlgorithm(make_model, population=100, seed=0)    # make_model() returns a new NeuralNetwork
for generation in range(50):
    evolution.step([play(evolution.model(i)) for i in range(100)])  # higher is better
best = evolution.model(0)
```

`evolution.genomes` holds the weights of every network, one per row, to run them all at once with NumPy.

`EvolutionStrategy` (`Evolution/strategy.py`) works the same way, but moves a single network towards the best of its noisy copies: better for smooth problems, such as learning to walk.

## Reinforcement Learning

Q-learning fills a table with the reward to expect from each action in each state, by trial and error. No network, so only for a small number of states:

```python
from Reinforcement.q_learning import QLearning

agent = QLearning(states=64, actions=4, seed=0)
action = agent.act(state, exploration=0.1)
agent.learn(state, action, reward, next_state, done)
```

## Classic Algorithms

```python
from Cluster.dbscan import DBSCAN
from Cluster.kmeans import KMeans
from Neighbors.knn import KNeighborsClassifier
from Reduction.pca import PCA

knn = KNeighborsClassifier(k=5).fit(x, y)
knn.predict(new_x)
knn.neighbors(new_x)                 # which samples voted

groups = KMeans(k=3, random_state=0).fit(x)
groups.predict(x)
groups.history_                      # centers at every step

shapes = DBSCAN(eps=0.5, min_samples=5).fit(x)
shapes.labels_                       # group of each sample, -1 for outliers
shapes.order_                        # order in which samples joined

flat = PCA(n_components=2).fit(x)
flat.transform(x)                    # each sample in 2 numbers
flat.explained_variance_ratio_       # share of the variation kept
```

## Current Scope

Implemented:

- Tensor operations
- Basic AutoGrad
- Linear layers
- Activations
- Common losses
- Optimizers (SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam, Lion)
- Dataset
- Training loop
- Exportation
- DropOut
- Normalization
- Class Weight
- Tree
- RandomForest
- Gradient Boosting (simplified XGBoost)
- K-Nearest Neighbors
- K-Means
- DBSCAN
- PCA
- CNN (Conv2D, MaxPool2D, Flatten)
- GRU
- Early Stopping, Training History, Checkpoints
- Gradient Clipping
- Genetic Algorithm
- Evolution Strategy
- Q-Learning (table)

Not implemented yet:

- LSTM
- XLSTM
- Regularization
- K-Split Validation
- Data Augmentation
- PostProcess
