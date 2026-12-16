#!/usr/bin/env python3
"""Start Trek - run a trained Lunar Lander agent (DQN or PPO) in a display window.

Usage: python model.py ALGO MODEL [EPISODES]
"""
import os
import sys

USAGE = """USAGE
    python model.py ALGO MODEL [EPISODES]

DESCRIPTION
    ALGO        algorithm of the saved model: dqn or ppo
    MODEL       path to the saved model file
    EPISODES    number of episodes to run (default: 1)"""

ERROR_CODE = 84


def fail(message):
    print(f"model.py: error: {message}", file=sys.stderr)
    sys.exit(ERROR_CODE)


def main(argv):
    if len(argv) >= 1 and argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0
    if not 2 <= len(argv) <= 3:
        fail("expected 2 or 3 arguments, see 'python model.py -h'")

    algo, model_path = argv[0].lower(), argv[1]
    if algo not in ("dqn", "ppo"):
        fail(f"unknown algorithm '{argv[0]}' (expected dqn or ppo)")
    try:
        n_episodes = int(argv[2]) if len(argv) == 3 else 1
    except ValueError:
        fail(f"EPISODES must be an integer, got '{argv[2]}'")
    if n_episodes < 1:
        fail("EPISODES must be at least 1")
    if not os.path.isfile(model_path):
        fail(f"model file not found: {model_path}")

    try:
        import gymnasium as gym
        import numpy as np
        import torch
        import torch.nn as nn
    except ImportError as e:
        fail(f"missing dependency: {e}")

    # Networks: same layers as in the notebooks, so the saved weights fit.
    class QNetwork(nn.Module):
        def __init__(self, state_dim, n_actions, hidden):
            super().__init__()
            layers, size_in = [], state_dim
            for size_out in hidden:
                layers += [nn.Linear(size_in, size_out), nn.ReLU()]
                size_in = size_out
            layers.append(nn.Linear(size_in, n_actions))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    def mlp(size_in, hidden, size_out):
        layers = []
        for size in hidden:
            layers += [nn.Linear(size_in, size), nn.Tanh()]
            size_in = size
        layers.append(nn.Linear(size_in, size_out))
        return nn.Sequential(*layers)

    class ActorCritic(nn.Module):
        def __init__(self, state_dim, n_actions, hidden):
            super().__init__()
            self.actor = mlp(state_dim, hidden, n_actions)
            self.critic = mlp(state_dim, hidden, 1)

    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        if checkpoint.get("algo") != algo:
            fail(f"this file contains a '{checkpoint.get('algo')}' model, but ALGO is '{algo}'")
        state_dim, n_actions = int(checkpoint["state_dim"]), int(checkpoint["n_actions"])
        hidden = tuple(checkpoint["hidden"])
        if algo == "dqn":
            network = QNetwork(state_dim, n_actions, hidden)
            network.load_state_dict(checkpoint["state_dict"])
            policy = network
        else:
            network = ActorCritic(state_dim, n_actions, hidden)
            network.load_state_dict(checkpoint["state_dict"])
            policy = network.actor
        policy.eval()
    except SystemExit:
        raise
    except Exception as e:
        fail(f"could not load model: {e}")

    def choose_action(state):
        """Best action according to the model: no exploration."""
        with torch.no_grad():
            tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            return int(policy(tensor).argmax(dim=1).item())

    # Display window by default. STARTTREK_HEADLESS=1 turns it off (machine without a screen).
    render_mode = None if os.environ.get("STARTTREK_HEADLESS") == "1" else "human"
    try:
        env = gym.make("LunarLander-v3", render_mode=render_mode)
        scores = []
        for episode in range(n_episodes):
            state, _ = env.reset(seed=1_000 + episode)
            total, done = 0.0, False
            while not done:
                state, reward, terminated, truncated, _ = env.step(choose_action(state))
                total += reward
                done = terminated or truncated
            scores.append(total)
            print(f"Episode {episode + 1}/{n_episodes}: score = {total:.1f}")
        env.close()
    except Exception as e:
        fail(f"environment error: {e}")

    if n_episodes > 1:
        print(f"Mean score over {n_episodes} episodes: {np.mean(scores):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))