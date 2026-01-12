import argparse
import pygame
from config import WINDOW_WIDTH, WINDOW_HEIGHT, FPS
from game.environment import QbertEnv, ACTIONS
from game.pygame_view import PygameView
from ai.agent_base import Agent
from ai.qlearning_agent import QLearningAgent
from ai.dqn_agent import DQNAgent
from ai.features import extract_state, extract_state_dqn

# Les mêmes events que dans main_humain + 1 en plus pour l'agent
ENEMY_EVENT = pygame.USEREVENT + 1
AGENT_EVENT = pygame.USEREVENT + 2


# ---------------------------
# 1) Entraînement de l'agent
# ---------------------------

N_EPISODES = 10000
MAX_STEPS = 500


def _create_agent(agent_type: str, n_actions: int, state_dim: int) -> Agent:
    if agent_type == "qlearning":
        return QLearningAgent(n_actions=n_actions)
    if agent_type == "dqn":
        try:
            return DQNAgent(n_actions=n_actions, state_dim=state_dim)
        except ImportError as exc:
            raise SystemExit(str(exc)) from exc
    raise ValueError(f"Agent inconnu: {agent_type}")


def _load_agent(agent_type: str, load_path: str) -> Agent:
    if agent_type == "qlearning":
        return QLearningAgent.load(load_path)
    if agent_type == "dqn":
        try:
            return DQNAgent.load(load_path)
        except ImportError as exc:
            raise SystemExit(str(exc)) from exc
    raise ValueError(f"Agent inconnu: {agent_type}")


def _feature_fn(agent_type: str):
    if agent_type == "dqn":
        return extract_state_dqn
    return extract_state


def _flag(value: str | None, default: bool) -> bool:
    if value == "on":
        return True
    if value == "off":
        return False
    return default


def _apply_curriculum(
    env: QbertEnv,
    episode: int,
    enabled: bool,
    easy_episodes: int,
    medium_episodes: int,
    medium_enemy_skip: int,
    medium_spawn_mult: float,
) -> None:
    if not enabled:
        env.auto_update_enemies = True
        env.enemy_update_skip = 1
        env.enemy_spawn_multiplier = 1.0
        return

    if episode <= easy_episodes:
        env.auto_update_enemies = False
        env.enemy_update_skip = 1
        env.enemy_spawn_multiplier = 0.0
    elif episode <= easy_episodes + medium_episodes:
        env.auto_update_enemies = True
        env.enemy_update_skip = max(1, medium_enemy_skip)
        env.enemy_spawn_multiplier = max(0.0, min(medium_spawn_mult, 1.0))
    else:
        env.auto_update_enemies = True
        env.enemy_update_skip = 1
        env.enemy_spawn_multiplier = 1.0


def _valid_action_indices(state, prev_pos: tuple[int, int] | None = None) -> list[int]:
    qr, qc = state.qbert_pos
    valids: list[int] = []
    backtracks: list[int] = []
    for idx, action in enumerate(ACTIONS):
        if action == "up_left":
            nr, nc = qr - 1, qc - 1
        elif action == "up_right":
            nr, nc = qr - 1, qc
        elif action == "down_left":
            nr, nc = qr + 1, qc
        else:  # down_right
            nr, nc = qr + 1, qc + 1

        if nr < 0 or nr >= len(state.grid):
            continue
        if nc < 0 or nc > nr:
            continue
        if prev_pos is not None and (nr, nc) == prev_pos:
            backtracks.append(idx)
        else:
            valids.append(idx)

    if prev_pos is not None and not valids:
        return backtracks
    return valids


def train_agent(
    episodes: int = N_EPISODES,
    max_steps: int = MAX_STEPS,
    checkpoint: str | None = None,
    save_every: int = 100,
    load_path: str | None = None,
    agent_type: str = "qlearning",
    feature_fn=extract_state,
    curriculum: bool = False,
    easy_episodes: int = 200,
    medium_episodes: int = 200,
    medium_enemy_skip: int = 2,
    medium_spawn_mult: float = 0.5,
    fixed_round: bool = False,
) -> Agent:
    """
    Entraine un agent (Q-learning ou DQN).
    Options : charger un checkpoint, sauvegarder periodiquement.

    Retourne l'agent entraine.
    """
    env = QbertEnv(level=1)
    state_dim = len(feature_fn(env.reset()))

    if load_path:
        print(f"Chargement du checkpoint depuis {load_path}...")
        agent = _load_agent(agent_type, load_path)
    else:
        agent = _create_agent(agent_type, len(ACTIONS), state_dim)

    for ep in range(1, episodes + 1):
        if fixed_round:
            env = QbertEnv(level=1)
        _apply_curriculum(
            env,
            ep,
            curriculum,
            easy_episodes,
            medium_episodes,
            medium_enemy_skip,
            medium_spawn_mult,
        )

        state = env.reset()
        s = feature_fn(state)

        done = False
        total_r = 0.0
        steps = 0

        while not done and steps < max_steps:
            valid_actions = _valid_action_indices(state, env.prev_qbert_pos)
            action_idx = agent.act(s, valid_actions=valid_actions)
            action_str = ACTIONS[action_idx]

            next_state, reward, done, info = env.step(action_str)
            s2 = feature_fn(next_state)

            agent.observe(s, action_idx, reward, s2, done)

            s = s2
            state = next_state
            total_r += reward
            steps += 1

        agent.end_episode(ep)
        epsilon = getattr(agent, "epsilon", 0.0)
        loss = getattr(agent, "last_loss", None)
        loss_str = f" | loss={loss:.4f}" if loss is not None else ""
        print(f"Épisode {ep} | reward={total_r:.1f} | steps={steps} | epsilon={epsilon:.4f}{loss_str}")

        # Sauvegarde périodique
        if checkpoint and save_every > 0 and ep % save_every == 0:
            try:
                agent.save(checkpoint)
                print(f"Checkpoint sauvegardé: {checkpoint} (épisode {ep})")
            except Exception as e:
                print(f"Erreur lors de la sauvegarde du checkpoint : {e}")

    return agent


# ---------------------------
# 2) Démo LIVE avec Pygame
# ---------------------------

def demo_live(agent: Agent, feature_fn, episodes: int = 5) -> None:
    """
    Affiche Q*bert contrôlé par l'IA dans la fenêtre Pygame,
    avec des déplacements plus lents et plus "humains".
    On réutilise PygameView exactement comme dans main_humain.
    """
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Q*bert – Agent IA")
    clock = pygame.time.Clock()

    # Pas de timer ennemi ici : on synchronise les ennemis avec chaque action,
    # comme pendant l'entrainement (auto_update_enemies=True).
    pygame.time.set_timer(ENEMY_EVENT, 0)
    # Nouveau : l'agent joue une action toutes les 350 ms (à ajuster si tu veux)
    pygame.time.set_timer(AGENT_EVENT, 200)

    env = QbertEnv(level=1)
    env.auto_update_enemies = True
    state = env.reset()
    view = PygameView(screen)

    running = True
    done = False

    current_episode = 1

    while running and current_episode <= episodes:
        # ---------- GESTION ÉVÈNEMENTS ----------
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == AGENT_EVENT and not done:
                # L'agent choisit une action de manière gloutonne
                features = feature_fn(state)
                valid_actions = _valid_action_indices(state, env.prev_qbert_pos)
                action_idx = agent.act(features, greedy=True, valid_actions=valid_actions)
                action_str = ACTIONS[action_idx]

                state, reward, done, info = env.step(action_str)

        # Si round terminé ou game over : on passe à l'épisode suivant
        if done:
            current_episode += 1
            if current_episode <= episodes:
                state = env.reset()
                done = False

        # ---------- AFFICHAGE ----------
        view.draw(state)
        clock.tick(FPS)

    pygame.quit()


def evaluate_agent(agent: Agent, feature_fn, episodes: int = 5, max_steps: int = MAX_STEPS) -> float:
    """Évalue l'agent en jouant quelques épisodes et retourne la récompense moyenne."""
    env = QbertEnv(level=1)
    total_rewards = 0.0

    # Évaluation en mode greedy
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0

    for _ in range(episodes):
        state = env.reset()
        done = False
        steps = 0
        ep_r = 0.0

        while not done and steps < max_steps:
            s = feature_fn(state)
            valid_actions = _valid_action_indices(state, env.prev_qbert_pos)
            action_idx = agent.act(s, greedy=True, valid_actions=valid_actions)
            action_str = ACTIONS[action_idx]
            state, reward, done, info = env.step(action_str)
            ep_r += reward
            steps += 1

        total_rewards += ep_r

    agent.epsilon = old_epsilon
    avg = total_rewards / episodes
    print(f"Évaluation : récompense moyenne sur {episodes} épisodes = {avg:.2f}")
    return avg


# ---------------------------
# 3) Point d'entrée
# ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "demo", "train-demo", "eval"], default="train-demo")
    parser.add_argument("--agent", choices=["qlearning", "dqn"], default="qlearning")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--checkpoint", type=str, default=None, help="Chemin pour sauvegarder le checkpoint")
    parser.add_argument("--load", type=str, default=None, help="Chemin vers un checkpoint préexistant à charger")
    parser.add_argument("--save-every", type=int, default=50, help="Sauvegarde checkpoint toutes les N épisodes (0 = jamais)")
    parser.add_argument("--eval-episodes", type=int, default=5, help="Nombre d'épisodes pour l'évaluation")
    parser.add_argument("--curriculum", choices=["on", "off"], default=None)
    parser.add_argument("--fixed-round", choices=["on", "off"], default=None)
    parser.add_argument("--easy-episodes", type=int, default=200)
    parser.add_argument("--medium-episodes", type=int, default=200)
    parser.add_argument("--medium-enemy-skip", type=int, default=2)
    parser.add_argument("--medium-spawn-mult", type=float, default=0.5)

    args = parser.parse_args()

    agent = None

    feature_fn = _feature_fn(args.agent)
    use_curriculum = _flag(args.curriculum, args.agent == "dqn")
    use_fixed_round = _flag(args.fixed_round, args.agent == "dqn")

    if args.mode in ("train", "train-demo"):
        print(f"Entraînement de l'agent {args.agent}...")
        agent = train_agent(
            episodes=args.episodes,
            max_steps=args.max_steps,
            checkpoint=args.checkpoint,
            save_every=args.save_every,
            load_path=args.load,
            agent_type=args.agent,
            feature_fn=feature_fn,
            curriculum=use_curriculum,
            easy_episodes=args.easy_episodes,
            medium_episodes=args.medium_episodes,
            medium_enemy_skip=args.medium_enemy_skip,
            medium_spawn_mult=args.medium_spawn_mult,
            fixed_round=use_fixed_round,
        )

        # Optionnel : sauvegarde finale
        if args.checkpoint:
            try:
                agent.save(args.checkpoint)
                print(f"Checkpoint final sauvegardé: {args.checkpoint}")
            except Exception as e:
                print(f"Erreur lors de la sauvegarde finale : {e}")

    elif args.mode == "demo":
        if args.load is None:
            raise SystemExit("Pour la démo, fournissez --load path_vers_checkpoint")
        print(f"Chargement de l'agent depuis {args.load} pour la démo...")
        agent = _load_agent(args.agent, args.load)

    elif args.mode == "eval":
        if args.load is None:
            raise SystemExit("Pour l'évaluation, fournissez --load path_vers_checkpoint")
        print(f"Chargement de l'agent depuis {args.load} pour l'évaluation...")
        agent = _load_agent(args.agent, args.load)

    # Si on a un agent chargé/entraîné : exploitation / démo / éval
    if agent is None:
        raise SystemExit("Aucun agent disponible. Choisissez --mode train/train-demo/demo/eval et/ou fournissez --load.")

    # Mode évaluation simple
    if args.mode == "eval":
        evaluate_agent(agent, feature_fn, episodes=args.eval_episodes, max_steps=args.max_steps)
        return

    # Réduction de l'exploration pour démonstration
    if hasattr(agent, "epsilon"):
        agent.epsilon = 0.0

    if args.mode == "train-demo":
        print("Évaluation rapide après entraînement...")
        evaluate_agent(agent, feature_fn, episodes=3, max_steps=args.max_steps)

    # Démo live
    print("Démonstration de l'agent en live...")
    demo_live(agent, feature_fn, episodes=5)


if __name__ == "__main__":
    main()
