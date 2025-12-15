from __future__ import annotations

import random
import pickle
from pathlib import Path
from typing import Dict, Tuple, List

from .agent_base import Agent

State = Tuple[int, ...]


class QLearningAgent(Agent):
    """
    Agent Q-learning tabulaire (off-policy) :

        Q(s,a) <- Q(s,a) + lr * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]

    On utilise une politique eps-greedy pour le choix des actions.
    """

    def __init__(
        self,
        n_actions: int,
        lr: float = 0.05,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.999,
    ):
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table : dict[State, List[Q-values]]
        self.q: Dict[State, List[float]] = {}
    # petite optimisation : clé par défaut pour q-values

    def _ensure_state(self, state: State) -> None:
        """Initialise Q(s,·) à 0 si l'état n'est pas encore connu."""
        if state not in self.q:
            self.q[state] = [0.0 for _ in range(self.n_actions)]

    def act(self, state: State) -> int:
        """Choix d'action eps-greedy."""
        self._ensure_state(state)
        # Exploration
        if random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)

        # Exploitation
        q_values = self.q[state]
        best_action = max(range(self.n_actions), key=lambda a: q_values[a])
        return best_action

    def observe(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        done: bool,
    ) -> None:
        """Mise à jour Q-learning."""
        self._ensure_state(state)
        self._ensure_state(next_state)

        q_sa = self.q[state][action]
        target = reward
        if not done:
            target += self.gamma * max(self.q[next_state])

        self.q[state][action] = q_sa + self.lr * (target - q_sa)

    def end_episode(self, episode: int) -> None:
        """Décroissance de epsilon en fin d'épisode."""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            if self.epsilon < self.epsilon_min:
                self.epsilon = self.epsilon_min

    # -------------------------
    # Utilities / persistence
    # -------------------------
    def save(self, path: str | Path) -> None:
        """Sauve la Q-table sur disque (pickle)."""
        p = Path(path)
        with p.open("wb") as f:
            pickle.dump({"n_actions": self.n_actions, "q": self.q}, f)

    @classmethod
    def load(cls, path: str | Path) -> "QLearningAgent":
        """Charge une Q-table depuis le disque et renvoie un agent initialisé."""
        p = Path(path)
        with p.open("rb") as f:
            data = pickle.load(f)

        agent = cls(n_actions=data.get("n_actions", 4))
        agent.q = data.get("q", {})
        return agent

    def get_q(self, state: State, action: int) -> float:
        """Retourne la valeur Q(s,a) (0.0 si inconnue)."""
        self._ensure_state(state)
        return self.q[state][action]

    def set_q(self, state: State, action: int, value: float) -> None:
        """Fixe la valeur Q(s,a) (utile pour tests)."""
        self._ensure_state(state)
        self.q[state][action] = value
