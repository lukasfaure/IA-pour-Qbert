from __future__ import annotations

import random
import math
from collections import deque
from pathlib import Path
from typing import Deque, List, Tuple

from .agent_base import Agent

try:
    import torch
    from torch import nn
except Exception as exc:  # pragma: no cover - depends on optional torch install
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

State = Tuple[int, ...]


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self._buffer: Deque[Tuple[State, int, float, State, bool]] = deque(maxlen=capacity)

    def push(self, state: State, action: int, reward: float, next_state: State, done: bool) -> None:
        self._buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> List[Tuple[State, int, float, State, bool]]:
        return random.sample(self._buffer, batch_size)

    def __len__(self) -> int:
        return len(self._buffer)


if torch is not None:

    class QNetwork(nn.Module):
        def __init__(self, input_dim: int, output_dim: int, hidden_sizes: Tuple[int, ...]) -> None:
            super().__init__()
            layers = []
            prev = input_dim
            for h in hidden_sizes:
                layers.append(nn.Linear(prev, h))
                layers.append(nn.ReLU())
                prev = h
            layers.append(nn.Linear(prev, output_dim))
            self.net = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


class DQNAgent(Agent):
    """
    Deep Q-Network (DQN) agent using experience replay and a target network.
    """

    def __init__(
        self,
        n_actions: int,
        state_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 2500.0,
        batch_size: int = 128,
        buffer_size: int = 100_000,
        min_buffer_size: int = 2_000,
        target_update_every: int = 1,
        hidden_sizes: Tuple[int, ...] = (128, 128),
        gradient_clip_norm: float | None = 5.0,
        tau: float = 0.005,
        device: str | None = None,
    ) -> None:
        if torch is None or nn is None:
            raise ImportError(
                "DQNAgent requires torch. Install it with `pip install torch`."
            ) from _TORCH_IMPORT_ERROR

        self.n_actions = n_actions
        self.state_dim = state_dim
        self.lr = lr
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.min_buffer_size = min_buffer_size
        self.target_update_every = target_update_every
        self.hidden_sizes = hidden_sizes
        self.gradient_clip_norm = gradient_clip_norm
        self.tau = tau

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.policy_net = QNetwork(state_dim, n_actions, hidden_sizes).to(self.device)
        self.target_net = QNetwork(state_dim, n_actions, hidden_sizes).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.AdamW(self.policy_net.parameters(), lr=lr, amsgrad=True)
        self.loss_fn = nn.SmoothL1Loss()

        self.replay = ReplayBuffer(buffer_size)
        self.train_steps = 0
        self.last_loss: float | None = None
        self.global_steps = 0

    def _state_tensor(self, state: State) -> torch.Tensor:
        return torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

    def act(
        self,
        state: State,
        greedy: bool = False,
        valid_actions: list[int] | None = None,
    ) -> int:
        if not greedy:
            self.global_steps += 1
            self.epsilon = self.epsilon_min + (1.0 - self.epsilon_min) * math.exp(
                -1.0 * self.global_steps / self.epsilon_decay
            )
        actions = valid_actions if valid_actions else list(range(self.n_actions))

        if (not greedy) and random.random() < self.epsilon:
            return random.choice(actions)

        with torch.no_grad():
            q_values = self.policy_net(self._state_tensor(state)).squeeze(0)
            if actions and len(actions) < self.n_actions:
                masked = torch.full_like(q_values, -1e9)
                masked[actions] = q_values[actions]
                return int(torch.argmax(masked).item())
            return int(torch.argmax(q_values).item())

    def observe(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        done: bool,
    ) -> None:
        self.replay.push(state, action, reward, next_state, done)
        if len(self.replay) < self.min_buffer_size:
            return

        batch = self.replay.sample(self.batch_size)
        states = torch.tensor([b[0] for b in batch], dtype=torch.float32, device=self.device)
        actions = torch.tensor([b[1] for b in batch], dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor([b[3] for b in batch], dtype=torch.float32, device=self.device)
        dones = torch.tensor([b[4] for b in batch], dtype=torch.float32, device=self.device).unsqueeze(1)

        q_values = self.policy_net(states).gather(1, actions)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1, keepdim=True)[0]
            target = rewards + (1.0 - dones) * self.gamma * next_q

        loss = self.loss_fn(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        if self.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.gradient_clip_norm)
        self.optimizer.step()

        self.last_loss = float(loss.item())
        self.train_steps += 1
        if self.train_steps % self.target_update_every == 0:
            for target_param, param in zip(self.target_net.parameters(), self.policy_net.parameters()):
                target_param.data.mul_(1.0 - self.tau)
                target_param.data.add_(self.tau * param.data)

    def end_episode(self, episode: int) -> None:
        return

    def save(self, path: str | Path) -> None:
        data = {
            "n_actions": self.n_actions,
            "state_dim": self.state_dim,
            "lr": self.lr,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "batch_size": self.batch_size,
            "buffer_size": self.buffer_size,
            "min_buffer_size": self.min_buffer_size,
            "target_update_every": self.target_update_every,
            "hidden_sizes": self.hidden_sizes,
            "gradient_clip_norm": self.gradient_clip_norm,
            "tau": self.tau,
            "train_steps": self.train_steps,
            "global_steps": self.global_steps,
            "policy_state": self.policy_net.state_dict(),
            "target_state": self.target_net.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
        }
        torch.save(data, Path(path))

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "DQNAgent":
        if torch is None or nn is None:
            raise ImportError(
                "DQNAgent requires torch. Install it with `pip install torch`."
            ) from _TORCH_IMPORT_ERROR

        data = torch.load(Path(path), map_location=device or "cpu")
        state_dim = data.get("state_dim", 0)
        if not state_dim:
            raise ValueError("Checkpoint DQN invalide: state_dim manquant.")

        agent = cls(
            n_actions=data.get("n_actions", 4),
            state_dim=state_dim,
            lr=data.get("lr", 3e-4),
            gamma=data.get("gamma", 0.99),
            epsilon=data.get("epsilon", 1.0),
            epsilon_min=data.get("epsilon_min", 0.05),
            epsilon_decay=data.get("epsilon_decay", 2500.0),
            batch_size=data.get("batch_size", 128),
            buffer_size=data.get("buffer_size", 100_000),
            min_buffer_size=data.get("min_buffer_size", 2_000),
            target_update_every=data.get("target_update_every", 1),
            hidden_sizes=tuple(data.get("hidden_sizes", (128, 128))),
            gradient_clip_norm=data.get("gradient_clip_norm", 5.0),
            tau=data.get("tau", 0.005),
            device=device,
        )
        agent.policy_net.load_state_dict(data["policy_state"])
        agent.target_net.load_state_dict(data.get("target_state", data["policy_state"]))
        if "optimizer_state" in data:
            agent.optimizer.load_state_dict(data["optimizer_state"])
        agent.train_steps = data.get("train_steps", 0)
        agent.global_steps = data.get("global_steps", 0)
        agent.epsilon = data.get("epsilon", agent.epsilon)
        return agent
