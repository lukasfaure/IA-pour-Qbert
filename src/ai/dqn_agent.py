from __future__ import annotations

import random
import math
import numpy as np
from pathlib import Path
from typing import Tuple

from .agent_base import Agent
from .features import flip_state_horizontal

try:
    import torch
    from torch import nn
except Exception as exc:  # pragma: no cover - depends on optional torch install
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

State = Tuple[float, ...] | list | np.ndarray
ActionMask = list[bool] | np.ndarray | None


class ReplayBuffer:
    def __init__(self, capacity: int, state_shape: tuple[int, ...], n_actions: int) -> None:
        self.capacity = capacity
        self.state_shape = state_shape
        self.n_actions = n_actions
        self.states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.next_states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
        self.next_masks = np.ones((capacity, n_actions), dtype=np.bool_)
        self.pos = 0
        self.size = 0

    @staticmethod
    def _to_state_array(state: State) -> np.ndarray:
        return np.asarray(state, dtype=np.float32)

    def push(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        done: bool,
        next_valid_mask: ActionMask,
    ) -> int:
        idx = self.pos
        self.states[idx] = self._to_state_array(state)
        self.next_states[idx] = self._to_state_array(next_state)
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.dones[idx] = 1.0 if done else 0.0
        if next_valid_mask is None:
            self.next_masks[idx].fill(True)
        else:
            self.next_masks[idx] = np.asarray(next_valid_mask, dtype=np.bool_)

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return idx

    def sample(self, batch_size: int, beta: float | None = None):
        if self.size == 0:
            raise ValueError("ReplayBuffer vide.")
        indices = np.random.randint(0, self.size, size=batch_size)
        batch = (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
            self.next_masks[indices],
        )
        return batch, indices, None

    def __len__(self) -> int:
        return self.size


class PrioritizedReplayBuffer:
    def __init__(
        self,
        capacity: int,
        state_shape: tuple[int, ...],
        n_actions: int,
        alpha: float = 0.6,
        eps: float = 1e-6,
    ) -> None:
        self.base = ReplayBuffer(capacity, state_shape, n_actions)
        self.alpha = alpha
        self.eps = eps
        self.priorities = np.zeros((capacity,), dtype=np.float32)

    def push(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        done: bool,
        next_valid_mask: ActionMask,
    ) -> None:
        max_prio = float(self.priorities[: self.base.size].max()) if self.base.size > 0 else 1.0
        idx = self.base.push(state, action, reward, next_state, done, next_valid_mask)
        self.priorities[idx] = max_prio

    def sample(self, batch_size: int, beta: float):
        if self.base.size == 0:
            raise ValueError("PrioritizedReplayBuffer vide.")
        prios = self.priorities[: self.base.size]
        scaled = prios ** self.alpha
        total = float(scaled.sum())
        if total <= 0.0:
            scaled = np.ones_like(prios)
            total = float(scaled.sum())
        probs = scaled / total
        indices = np.random.choice(self.base.size, size=batch_size, p=probs)
        weights = (self.base.size * probs[indices]) ** (-beta)
        max_w = float(weights.max()) if weights.size else 1.0
        weights = weights / max_w
        batch = (
            self.base.states[indices],
            self.base.actions[indices],
            self.base.rewards[indices],
            self.base.next_states[indices],
            self.base.dones[indices],
            self.base.next_masks[indices],
        )
        return batch, indices, weights.astype(np.float32)

    def update_priorities(self, indices: list[int] | np.ndarray, priorities: list[float]) -> None:
        self.priorities[np.asarray(indices, dtype=np.int64)] = np.asarray(priorities, dtype=np.float32) + self.eps

    def __len__(self) -> int:
        return len(self.base)


if torch is not None:

    class QNetwork(nn.Module):
        def __init__(
            self,
            input_shape: int | tuple[int, int, int],
            output_dim: int,
            hidden_sizes: Tuple[int, ...],
        ) -> None:
            super().__init__()
            if not hidden_sizes:
                raise ValueError("hidden_sizes ne peut pas être vide.")

            self.use_conv = isinstance(input_shape, tuple)
            if self.use_conv:
                in_channels, height, width = input_shape
                self.conv = nn.Sequential(
                    nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.ReLU(),
                )
                with torch.no_grad():
                    dummy = torch.zeros(1, in_channels, height, width)
                    conv_out = self.conv(dummy)
                    conv_dim = int(conv_out.view(1, -1).size(1))
                self.shared = self._mlp(conv_dim, hidden_sizes)
            else:
                self.shared = self._mlp(int(input_shape), hidden_sizes)

            feature_dim = hidden_sizes[-1]
            self.value_stream = nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, 1),
            )
            self.adv_stream = nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, output_dim),
            )
            self._init_weights()

        @staticmethod
        def _mlp(input_dim: int, hidden_sizes: Tuple[int, ...]) -> nn.Sequential:
            layers = []
            prev = input_dim
            for h in hidden_sizes:
                layers.append(nn.Linear(prev, h))
                layers.append(nn.ReLU())
                prev = h
            return nn.Sequential(*layers)

        def _init_weights(self) -> None:
            gain = nn.init.calculate_gain("relu")
            for module in self.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.orthogonal_(module.weight, gain=gain)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Linear):
                    nn.init.orthogonal_(module.weight, gain=gain)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

            nn.init.orthogonal_(self.value_stream[-1].weight, gain=1.0)
            if self.value_stream[-1].bias is not None:
                nn.init.zeros_(self.value_stream[-1].bias)
            nn.init.orthogonal_(self.adv_stream[-1].weight, gain=1.0)
            if self.adv_stream[-1].bias is not None:
                nn.init.zeros_(self.adv_stream[-1].bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.use_conv:
                x = self.conv(x)
                x = torch.flatten(x, 1)
            x = self.shared(x)
            value = self.value_stream(x)
            advantage = self.adv_stream(x)
            return value + advantage - advantage.mean(dim=1, keepdim=True)


class DQNAgent(Agent):
    """
    Deep Q-Network (DQN) agent using experience replay and a target network.
    """

    def __init__(
        self,
        n_actions: int,
        state_dim: int | tuple[int, int, int],
        lr: float = 3e-4,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 2500.0,
        batch_size: int = 128,
        buffer_size: int = 100_000,
        min_buffer_size: int = 2_000,
        target_update_every: int = 1,
        hidden_sizes: Tuple[int, ...] = (256, 256),
        gradient_clip_norm: float | None = 5.0,
        tau: float = 0.005,
        device: str | None = None,
        reward_clip: float | None = None,
        reward_scale: float = 100.0,
        use_per: bool = True,
        per_alpha: float = 0.6,
        per_beta: float = 0.4,
        per_beta_frames: int = 100_000,
    ) -> None:
        if torch is None or nn is None:
            raise ImportError(
                "DQNAgent requires torch. Install it with `pip install torch`."
            ) from _TORCH_IMPORT_ERROR

        self.n_actions = n_actions
        self.state_dim = state_dim
        self.state_shape = state_dim if isinstance(state_dim, tuple) else (state_dim,)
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
        self.reward_clip = reward_clip
        self.reward_scale = reward_scale
        self.use_per = use_per
        self.per_alpha = per_alpha
        self.per_beta_start = per_beta
        self.per_beta_frames = per_beta_frames
        self.mirror_prob = 1.0

        if device is None:
            has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            if has_mps:
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = torch.device(device)

        self.policy_net = QNetwork(state_dim, n_actions, hidden_sizes).to(self.device)
        self.target_net = QNetwork(state_dim, n_actions, hidden_sizes).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.AdamW(self.policy_net.parameters(), lr=lr, amsgrad=True)
        self.loss_fn = nn.SmoothL1Loss(reduction="none")

        if self.use_per:
            self.replay = PrioritizedReplayBuffer(
                buffer_size,
                self.state_shape,
                self.n_actions,
                alpha=self.per_alpha,
            )
        else:
            self.replay = ReplayBuffer(buffer_size, self.state_shape, self.n_actions)
        self.train_steps = 0
        self.last_loss: float | None = None
        self.global_steps = 0

    def _state_tensor(self, state: State) -> torch.Tensor:
        if isinstance(state, torch.Tensor):
            tensor = state
        else:
            arr = np.asarray(state, dtype=np.float32)
            tensor = torch.from_numpy(arr)
        if tensor.dim() == len(self.state_shape):
            tensor = tensor.unsqueeze(0)
        return tensor.to(self.device)

    def _process_reward(self, reward: float) -> float:
        scaled = reward / self.reward_scale
        if self.reward_clip is not None:
            return max(-self.reward_clip, min(self.reward_clip, scaled))
        return scaled

    def _mirror_action(self, action: int) -> int:
        if self.n_actions != 4:
            return action
        mapping = {0: 1, 1: 0, 2: 3, 3: 2}
        return mapping.get(action, action)

    def _mirror_mask(self, mask: ActionMask) -> ActionMask:
        if mask is None or self.n_actions != 4:
            return mask
        values = list(mask)
        if len(values) != 4:
            return mask
        values[0], values[1] = values[1], values[0]
        values[2], values[3] = values[3], values[2]
        return values

    def _mirror_state(self, state: State) -> State | None:
        arr = np.asarray(state, dtype=np.float32)
        if arr.ndim != 3:
            return None
        return flip_state_horizontal(arr)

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
        next_valid_mask: ActionMask = None,
    ) -> None:
        clipped_reward = self._process_reward(reward)
        self.replay.push(state, action, clipped_reward, next_state, done, next_valid_mask)
        if random.random() < self.mirror_prob:
            mirrored_state = self._mirror_state(state)
            mirrored_next_state = self._mirror_state(next_state)
            if mirrored_state is not None and mirrored_next_state is not None:
                mirrored_action = self._mirror_action(action)
                mirrored_mask = self._mirror_mask(next_valid_mask)
                self.replay.push(
                    mirrored_state,
                    mirrored_action,
                    clipped_reward,
                    mirrored_next_state,
                    done,
                    mirrored_mask,
                )
        if len(self.replay) < self.min_buffer_size:
            return

        if self.use_per:
            beta = min(
                1.0,
                self.per_beta_start
                + (1.0 - self.per_beta_start) * (self.train_steps / self.per_beta_frames),
            )
            batch, indices, weights = self.replay.sample(self.batch_size, beta)
            weight_tensor = torch.from_numpy(weights).to(self.device)
        else:
            batch, indices, _ = self.replay.sample(self.batch_size, None)
            weight_tensor = None

        states_np, actions_np, rewards_np, next_states_np, dones_np, next_masks_np = batch
        states = torch.from_numpy(states_np).to(self.device)
        actions = torch.from_numpy(actions_np).to(self.device).unsqueeze(1)
        rewards = torch.from_numpy(rewards_np).to(self.device).unsqueeze(1)
        next_states = torch.from_numpy(next_states_np).to(self.device)
        dones = torch.from_numpy(dones_np).to(self.device).unsqueeze(1)
        mask_tensor = torch.from_numpy(next_masks_np.astype(np.bool_)).to(self.device)

        q_values = self.policy_net(states).gather(1, actions)
        with torch.no_grad():
            # Double DQN: action selection on policy net, value from target net.
            policy_next = self.policy_net(next_states)
            target_next = self.target_net(next_states)
            invalid = ~mask_tensor
            policy_next = policy_next.masked_fill(invalid, -1e9)
            target_next = target_next.masked_fill(invalid, -1e9)
            next_actions = policy_next.argmax(1, keepdim=True)
            next_q = target_next.gather(1, next_actions)
            target = rewards + (1.0 - dones) * self.gamma * next_q

        td_errors = target - q_values
        loss = self.loss_fn(q_values, target).squeeze(1)
        if weight_tensor is not None:
            loss = (loss * weight_tensor).mean()
        else:
            loss = loss.mean()
        self.optimizer.zero_grad()
        loss.backward()
        if self.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.gradient_clip_norm)
        self.optimizer.step()

        if self.use_per:
            priorities = np.abs(td_errors.detach().cpu().numpy().squeeze(1)) + 1e-6
            self.replay.update_priorities(indices, priorities)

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
            "state_shape": self.state_shape,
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
            "reward_clip": self.reward_clip,
            "reward_scale": self.reward_scale,
            "use_per": self.use_per,
            "per_alpha": self.per_alpha,
            "per_beta": self.per_beta_start,
            "per_beta_frames": self.per_beta_frames,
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
        state_shape = data.get("state_shape") or data.get("state_dim", 0)
        if isinstance(state_shape, list):
            state_shape = tuple(state_shape)
        if not state_shape:
            raise ValueError("Checkpoint DQN invalide: state_shape manquant.")

        agent = cls(
            n_actions=data.get("n_actions", 4),
            state_dim=state_shape,
            lr=data.get("lr", 3e-4),
            gamma=data.get("gamma", 0.99),
            epsilon=data.get("epsilon", 1.0),
            epsilon_min=data.get("epsilon_min", 0.05),
            epsilon_decay=data.get("epsilon_decay", 2500.0),
            batch_size=data.get("batch_size", 128),
            buffer_size=data.get("buffer_size", 100_000),
            min_buffer_size=data.get("min_buffer_size", 2_000),
            target_update_every=data.get("target_update_every", 1),
            hidden_sizes=tuple(data.get("hidden_sizes", (256, 256))),
            gradient_clip_norm=data.get("gradient_clip_norm", 5.0),
            tau=data.get("tau", 0.005),
            device=device,
            reward_clip=data.get("reward_clip", None),
            reward_scale=data.get("reward_scale", 100.0),
            use_per=data.get("use_per", True),
            per_alpha=data.get("per_alpha", 0.6),
            per_beta=data.get("per_beta", 0.4),
            per_beta_frames=data.get("per_beta_frames", 100_000),
        )
        agent.policy_net.load_state_dict(data["policy_state"])
        agent.target_net.load_state_dict(data.get("target_state", data["policy_state"]))
        if "optimizer_state" in data:
            agent.optimizer.load_state_dict(data["optimizer_state"])
        agent.train_steps = data.get("train_steps", 0)
        agent.global_steps = data.get("global_steps", 0)
        agent.epsilon = data.get("epsilon", agent.epsilon)
        return agent
