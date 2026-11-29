# MADDPG Simple Spread experiment

`MADDPG.ipynb` defines and trains a two-agent MADDPG model on the MPE2 Simple Spread cooperative navigation benchmark. The agents try to cover landmarks while avoiding collisions. Environment, evaluation, and plotting helpers are in `spread_environment.py`. This simulation does not connect to a Tello drone.

## Setup in VS Code

Open the project folder, install the Microsoft Python and Jupyter extensions, and create a Python 3.11 environment in the VS Code terminal:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt ipykernel
```

Open `MADDPG.ipynb`, select `.venv` as the notebook kernel, and run the cells in order. The default four episodes are an integration check; increase `EPISODES` for a longer experiment. Configure `EVAL_EVERY` and `PATIENCE` in the notebook to control evaluation and early stopping. Patience counts evaluations, not episodes.

Training saves the initial and best actor checkpoints, `metrics.csv`, and `learning.png` in the configured `RUN_DIR`. Change `RUN_DIR` for each run to avoid overwriting previous results. The plot compares mean per-agent returns for training, evaluation, and a random baseline; higher returns are better. The notebook also reports landmark coverage accuracy on separate evaluation seeds and can create a labeled GIF. Checkpoints contain actors for evaluation, not optimizer state for resuming training. The time limit is treated as terminal for critic updates. Repeat runs with different seeds before drawing conclusions; improvement is not guaranteed.

## Simple Tag

Open `Simple_Tag.ipynb` and run the cells in order. Three two-axis chaser actors train against a fixed random or fleeing evader. Configure the opponent, pursuit shaping weight, learning rate, exploration noise, and training length in the notebook. Each run uses a unique directory containing its configuration, checkpoints, metrics, plot, and labeled GIF. Per-chaser evaluation reports path length, distance reduction, and capture involvement; benchmark returns exclude pursuit shaping.

The notebook retains an optional section for evaluating older five-action checkpoints from `runs/simple_tag`. These cannot initialize the new two-axis model. Repeat training with multiple seeds and evaluate against both fixed opponents before drawing conclusions.
