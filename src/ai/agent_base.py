from abc import ABC, abstractmethod
from typing import Tuple


class Agent(ABC):

    @abstractmethod
    def act(
        self,
        state: Tuple[int, ...],
        greedy: bool = False,
        valid_actions: list[int] | None = None,
    ) -> int:
        """Choisit une action à partir de l'état (tuple d'entiers)."""
        raise NotImplementedError

    @abstractmethod
    def observe(self, state, action, reward, next_state, done):
        """Met à jour l’agent à partir de la transition (s,a,r,s')."""
        raise NotImplementedError

    def end_episode(self, episode: int):
        """Pour réduire epsilon, ou logger, en fin d’épisode."""
        pass
