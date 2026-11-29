"""Simple Spread environment, evaluation, and plotting helpers."""
import numpy as np
from mpe2 import simple_spread_v4


def make_env(render=False):
    return simple_spread_v4.parallel_env(N=2, continuous_actions=True, max_cycles=25,
                                         render_mode="human" if render else None)


def dimensions(env):
    agents = env.possible_agents
    obs_dim = env.observation_space(agents[0]).shape[0]
    action_space = env.action_space(agents[0])
    assert np.all(action_space.low == 0) and np.all(action_space.high == 1), "Unexpected action bounds"
    return len(agents), obs_dim, action_space.shape[0]


def evaluate(model, episodes, seed, render=False):
    env = make_env(render)
    agents = env.possible_agents
    rng = np.random.default_rng(seed)
    returns = []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            total = np.zeros(len(agents))
            while env.agents:
                observations = np.stack([obs[a] for a in agents])
                actions = (rng.uniform(0, 1, (len(agents), env.action_space(agents[0]).shape[0])).astype(np.float32)
                           if model is None else model.act(observations))
                obs, rewards, _, _, _ = env.step(dict(zip(agents, actions)))
                total += np.array([rewards[a] for a in agents])
            returns.append(total.mean())
    finally:
        env.close()
    return np.asarray(returns)


def plot(rows, output, title="Simple Spread: MADDPG", ylabel="Mean return per agent"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    training = [r for r in rows if r["train_return"] != ""]
    ax.plot([r["episode"] for r in training], [r["train_return"] for r in training], alpha=0.35, label="Training")
    evaluated = [r for r in rows if r["eval_return"] != ""]
    ax.plot([r["episode"] for r in evaluated], [r["eval_return"] for r in evaluated], label="Evaluation")
    ax.axhline(rows[0]["random_return"], linestyle="--", color="black", label="Random baseline")
    ax.set(xlabel="Episode", ylabel=ylabel, title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)

