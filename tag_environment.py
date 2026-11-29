"""Simple Tag setup and evaluation for cooperative predators and an evader."""
import numpy as np
from mpe2 import simple_tag_v4
from spread_environment import plot as _plot


def make_env(render=False, rgb=False, max_cycles=25):
    return simple_tag_v4.parallel_env(num_good=1, num_adversaries=3, num_obstacles=2,
                                     continuous_actions=True, max_cycles=max_cycles,
                                     render_mode='rgb_array' if rgb else 'human' if render else None)


def dimensions(env):
    agents = env.possible_agents
    obs_dim = max(env.observation_space(a).shape[0] for a in agents)
    action_dim = env.action_space(agents[0]).shape[0]
    for agent in agents:
        space = env.action_space(agent)
        if space.shape != (action_dim,) or not np.all(space.low == 0) or not np.all(space.high == 1):
            raise ValueError('Simple Tag requires identical continuous [0, 1] action spaces')
    return len(agents), obs_dim, action_dim


def pack_observations(observations, agents, obs_dim):
    result = np.zeros((len(agents), obs_dim), dtype=np.float32)
    for i, agent in enumerate(agents):
        if agent in observations:
            value = observations[agent]
            result[i, :len(value)] = value
    return result


def evaluate_details(model, episodes, seed):
    """Predator mean return and fraction of episodes with at least one capture."""
    if episodes <= 0:
        raise ValueError('episodes must be positive')
    env = make_env()
    agents = env.possible_agents
    predator_indices = [i for i, name in enumerate(agents) if name.startswith('adversary_')]
    obs_dim = dimensions(env)[1]
    rng = np.random.default_rng(seed)
    returns, captures = [], []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            totals = np.zeros(len(agents))
            caught = False
            while env.agents:
                packed = pack_observations(obs, agents, obs_dim)
                actions = (rng.uniform(0, 1, (len(agents), env.action_space(agents[0]).shape[0])).astype(np.float32)
                           if model is None else model.act(packed))
                obs, rewards, _, _, _ = env.step(dict(zip(agents, actions)))
                totals += np.array([rewards[a] for a in agents])
                world = env.unwrapped.world
                predators = [a for a in world.agents if a.adversary]
                prey = [a for a in world.agents if not a.adversary]
                caught |= any(np.linalg.norm(p.state.p_pos - q.state.p_pos) < p.size + q.size
                              for p in predators for q in prey)
            returns.append(totals[predator_indices].mean())
            captures.append(caught)
    finally:
        env.close()
    return np.asarray(returns), np.asarray(captures)


def evaluate(model, episodes, seed):
    return evaluate_details(model, episodes, seed)[0]


def capture_accuracy(model, episodes=20, seed=200001):
    return 100.0 * evaluate_details(model, episodes, seed)[1].mean()


def evaluate_fixed_evader(model, episodes=100, seed=300001):
    """Evaluate chasers against the same seeded random evader in each episode.

    With model=None, chasers also use seeded random actions. Movement is total
    path length, not displacement from the starting point.
    """
    if episodes <= 0:
        raise ValueError('episodes must be positive')
    env = make_env()
    agents = env.possible_agents
    predator_indices = [i for i, a in enumerate(agents) if a.startswith('adversary_')]
    prey_indices = [i for i, a in enumerate(agents) if not a.startswith('adversary_')]
    obs_dim = dimensions(env)[1]
    returns, captures, distances = [], [], []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            rng = np.random.default_rng(seed + episode)
            total = np.zeros(len(agents))
            movement = np.zeros(len(predator_indices))
            caught = False
            while env.agents:
                # Always draw all random actions so each policy sees the same evader actions.
                random_actions = rng.uniform(0, 1, (len(agents), env.action_space(agents[0]).shape[0])).astype(np.float32)
                actions = random_actions.copy() if model is None else model.act(pack_observations(obs, agents, obs_dim))
                actions[prey_indices] = random_actions[prey_indices]
                world = env.unwrapped.world
                before = np.stack([world.agents[i].state.p_pos.copy() for i in predator_indices])
                obs, rewards, _, _, _ = env.step(dict(zip(agents, actions)))
                after = np.stack([world.agents[i].state.p_pos.copy() for i in predator_indices])
                movement += np.linalg.norm(after - before, axis=1)
                total += np.array([rewards[a] for a in agents])
                predators = [a for a in world.agents if a.adversary]
                prey = [a for a in world.agents if not a.adversary]
                caught |= any(np.linalg.norm(p.state.p_pos - q.state.p_pos) < p.size + q.size
                              for p in predators for q in prey)
            returns.append(total[predator_indices].mean())
            captures.append(caught)
            distances.append(movement)
    finally:
        env.close()
    return {'mean_return': float(np.mean(returns)),
            'capture_rate': float(100 * np.mean(captures)),
            'mean_path_lengths': np.mean(distances, axis=0)}


def plot(rows, output):
    # Same metrics schema as Spread; labels are changed in the shared plotting helper.
    _plot(rows, output, title='Simple Tag: MADDPG', ylabel='Mean predator return')


def axes_to_environment(axes):
    """Convert signed x/y control to MPE's [idle, left, right, down, up]."""
    axes = np.clip(np.asarray(axes, dtype=np.float32), -1, 1)
    x, y = axes[..., 0], axes[..., 1]
    return np.stack((np.zeros_like(x), np.maximum(-x, 0), np.maximum(x, 0),
                     np.maximum(-y, 0), np.maximum(y, 0)), axis=-1)


def evader_action(env, policy, rng):
    """Fixed evader, either uniformly random signed axes or flee nearest chaser."""
    if policy == 'random':
        return rng.uniform(-1, 1, size=2).astype(np.float32)
    if policy != 'flee':
        raise ValueError('evader policy must be random or flee')
    world = env.unwrapped.world
    prey = next(a for a in world.agents if not a.adversary)
    nearest = min((a for a in world.agents if a.adversary),
                  key=lambda a: np.linalg.norm(prey.state.p_pos - a.state.p_pos))
    direction = prey.state.p_pos - nearest.state.p_pos
    norm = np.linalg.norm(direction)
    return (direction / norm if norm > 1e-8 else np.zeros(2)).astype(np.float32)


def pursuit_distances(env):
    world = env.unwrapped.world
    prey = next(a for a in world.agents if not a.adversary)
    return np.array([np.linalg.norm(a.state.p_pos - prey.state.p_pos)
                     for a in world.agents if a.adversary])


def captured_chasers(env):
    world = env.unwrapped.world
    prey = next(a for a in world.agents if not a.adversary)
    return np.array([np.linalg.norm(a.state.p_pos - prey.state.p_pos) < a.size + prey.size
                     for a in world.agents if a.adversary])


def labeled_frame(env):
    from PIL import Image, ImageDraw, ImageFont
    scene = Image.fromarray(env.render()).convert('RGB')
    draw = ImageDraw.Draw(scene)
    world = env.unwrapped.world
    cam_range = max(np.max(np.abs(entity.state.p_pos)) for entity in world.entities)
    try:
        font = ImageFont.truetype('arial.ttf', 14)
    except OSError:
        font = ImageFont.load_default()
    for i, agent in enumerate(world.agents):
        x, y = agent.state.p_pos
        px = (x / cam_range) * scene.width // 2 * 0.9 + scene.width // 2
        py = (-y / cam_range) * scene.height // 2 * 0.9 + scene.height // 2
        label = f'Chaser {i + 1}' if agent.adversary else 'Evader'
        bounds = draw.textbbox((0, 0), label, font=font, stroke_width=1)
        draw.text((px - (bounds[2]-bounds[0])/2, py - (bounds[3]-bounds[1])/2 - bounds[1]),
                  label, font=font, fill='white', stroke_width=1, stroke_fill='black')
    return np.asarray(scene)


def rollout(model, opponent='random', seed=1, max_cycles=25, random_chasers=False, capture_frames=False):
    env = make_env(rgb=capture_frames, max_cycles=max_cycles)
    agents = env.possible_agents
    obs_dim = dimensions(env)[1]
    rng = np.random.default_rng(seed)
    chaser_rng = np.random.default_rng(seed + 1000000)
    obs, _ = env.reset(seed=seed)
    total = np.zeros(3)
    path = np.zeros(3)
    distance_change = np.zeros(3)
    involved = np.zeros(3, dtype=bool)
    frames = []
    try:
        if capture_frames:
            frames.append(labeled_frame(env))
        while env.agents:
            packed = pack_observations(obs, agents, obs_dim)
            before_d = pursuit_distances(env)
            before_pos = np.stack([a.state.p_pos.copy() for a in env.unwrapped.world.agents if a.adversary])
            chaser_actions = chaser_rng.uniform(-1, 1, (3, 2)).astype(np.float32) if random_chasers else model.act(packed)
            evader = evader_action(env, opponent, rng)
            actions = axes_to_environment(np.vstack([chaser_actions, evader]))
            obs, rewards, _, _, _ = env.step(dict(zip(agents, actions)))
            after_pos = np.stack([a.state.p_pos.copy() for a in env.unwrapped.world.agents if a.adversary])
            path += np.linalg.norm(after_pos - before_pos, axis=1)
            distance_change += before_d - pursuit_distances(env)
            involved |= captured_chasers(env)
            total += np.array([rewards[a] for a in agents[:3]])
            if capture_frames:
                frames.append(labeled_frame(env))
    finally:
        env.close()
    return {'returns': total, 'path': path, 'distance_change': distance_change,
            'involved': involved, 'frames': frames}


def evaluate_chasers(model, opponent='random', episodes=100, seed=300001, random_chasers=False):
    if episodes <= 0:
        raise ValueError('episodes must be positive')
    records = [rollout(model, opponent, seed+i, random_chasers=random_chasers) for i in range(episodes)]
    return {'capture_rate': 100*np.mean([r['involved'].any() for r in records]),
            'return': np.mean([r['returns'] for r in records], axis=0),
            'path': np.mean([r['path'] for r in records], axis=0),
            'distance_change': np.mean([r['distance_change'] for r in records], axis=0),
            'capture_involvement': 100*np.mean([r['involved'] for r in records], axis=0)}
