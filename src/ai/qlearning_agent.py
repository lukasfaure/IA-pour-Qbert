from __future__ import annotations

import random
from typing import Dict, Tuple, List

from .agent_base import Agent

State = Tuple[int, ...]


class QLearningAgent(Agent):
    """
    Agent Q-learning tabulaire (off-policy) :

        Q(s,a) ← Q(s,a) + lr * [ r + gamma * max_a' Q(s',a') − Q(s,a) ]

    On utilise une politique ε-greedy pour le choix des actions.
    """

    def __init__(
        self,
        n_actions: int,
        lr: float = 0.05,          # learning rate un peu plus petit
        gamma: float = 0.99,
        epsilon: float = 1.0,      # explore beaucoup au début
        epsilon_min: float = 0.05, # ne descend pas trop bas
        epsilon_decay: float = 0.999,  # décroît très doucement
    ):
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table : dict[State, List[Q-values]]
        self.q: Dict[State, List[float]] = {}

    # ------------------------------------------------------------------
    # Helpers internes
    # ------------------------------------------------------------------
    def _ensure_state(self, state: State) -> None:
        """Initialise Q(s,·) à 0 si l'état n'est pas encore connu."""
        if state not in self.q:
            self.q[state] = [0.0 for _ in range(self.n_actions)]

    # ------------------------------------------------------------------
    # Méthodes de l'Agent
    # ------------------------------------------------------------------
    def act(self, state: State) -> int:
        """
        Choix d'action ε-greedy :
          - avec prob. ε : action aléatoire (exploration)
          - sinon : argmax_a Q(s,a) (exploitation)
        """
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
        """
        Met à jour Q(s,a) selon la règle de Q-learning.
        """
        self._ensure_state(state)
        self._ensure_state(next_state)

        q_sa = self.q[state][action]
        target = reward

        if not done:
            target += self.gamma * max(self.q[next_state])

        # Mise à jour incrémentale
        self.q[state][action] = q_sa + self.lr * (target - q_sa)

    def end_episode(self, episode: int) -> None:
        """
        Décroissance de ε en fin d'épisode.
        """
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            if self.epsilon < self.epsilon_min:
                self.epsilon = self.epsilon_min
