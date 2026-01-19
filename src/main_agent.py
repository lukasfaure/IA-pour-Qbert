import argparse
import pygame
from config import WINDOW_WIDTH, WINDOW_HEIGHT, FPS
from game.environment import QbertEnv, ACTIONS
from game.pygame_view import PygameView
from game.constants import CUBE_STATE_FINAL
from game.audio import AudioManager
from ai.agent_base import Agent
from ai.qlearning_agent import QLearningAgent
from ai.dqn_agent import DQNAgent
from ai.features import FeatureExtractor, extract_state
import config

# Les mêmes events que dans main_humain + 1 en plus pour l'agent
ENEMY_EVENT = pygame.USEREVENT + 1
AGENT_EVENT = pygame.USEREVENT + 2


# ---------------------------
# 1) Entraînement de l'agent
# ---------------------------

N_EPISODES = 10000
MAX_STEPS = 800


def _create_agent(
    agent_type: str,
    n_actions: int,
    state_dim: int,
    dqn_params: dict | None = None,
) -> Agent:
    if agent_type == "qlearning":
        return QLearningAgent(n_actions=n_actions)
    if agent_type == "dqn":
        try:
            params = dqn_params or {}
            return DQNAgent(n_actions=n_actions, state_dim=state_dim, **params)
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
    _ = agent_type
    return extract_state


def _build_extractor(agent_type: str) -> FeatureExtractor | None:
    if agent_type == "dqn":
        return FeatureExtractor()
    return None


def _flag(value: str | None, default: bool) -> bool:
    if value == "on":
        return True
    if value == "off":
        return False
    return default


def _parse_hidden_sizes(value: str) -> tuple[int, ...]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("hidden_sizes doit contenir au moins 1 entier.")
    sizes = []
    for part in parts:
        if not part.isdigit():
            raise argparse.ArgumentTypeError(f"hidden_sizes invalide: {part}")
        size = int(part)
        if size <= 0:
            raise argparse.ArgumentTypeError(f"hidden_sizes invalide: {part}")
        sizes.append(size)
    return tuple(sizes)


def _infer_state_shape(features):
    if hasattr(features, "shape"):
        return tuple(features.shape)
    if (
        isinstance(features, list)
        and features
        and isinstance(features[0], list)
        and features[0]
        and isinstance(features[0][0], list)
    ):
        return (len(features), len(features[0]), len(features[0][0]))
    return len(features)


def _extract_features(feature_fn, extractor: FeatureExtractor | None, state, reset: bool = False):
    if extractor is not None:
        return extractor.reset(state) if reset else extractor.step(state)
    try:
        return feature_fn(state, reset=reset)
    except TypeError:
        return feature_fn(state)


def _count_final_cubes(state) -> int:
    count = 0
    for row in state.grid:
        for value in row:
            if value == CUBE_STATE_FINAL:
                count += 1
    return count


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
        env.enemy_update_skip = 2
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
        env.enemy_update_skip = 2
        env.enemy_spawn_multiplier = 1.0


def _valid_action_indices(state, prev_pos: tuple[int, int] | None = None) -> list[int]:
    qr, qc = state.qbert_pos
    valids: list[int] = []
    backtracks: list[int] = []

    def _disc_jump_available(action: str) -> bool:
        for disc in state.discs:
            if not disc.active:
                continue
            if action == "up_left" and disc.side == "left" and qr == disc.row and qc == 0:
                return True
            if (
                action == "up_right"
                and disc.side == "right"
                and qr == disc.row
                and qc == disc.row
            ):
                return True
        return False

    for idx, action in enumerate(ACTIONS):
        if action == "up_left":
            nr, nc = qr - 1, qc - 1
        elif action == "up_right":
            nr, nc = qr - 1, qc
        elif action == "down_left":
            nr, nc = qr + 1, qc
        else:  # down_right
            nr, nc = qr + 1, qc + 1

        invalid = nr < 0 or nr >= len(state.grid) or nc < 0 or nc > nr
        if invalid:
            if _disc_jump_available(action):
                valids.append(idx)
            continue
        if prev_pos is not None and (nr, nc) == prev_pos:
            backtracks.append(idx)
        else:
            valids.append(idx)

    if prev_pos is not None and not valids:
        return backtracks
    return valids


def _valid_action_mask(state, prev_pos: tuple[int, int] | None = None) -> list[bool]:
    mask = [False] * len(ACTIONS)
    for idx in _valid_action_indices(state, prev_pos):
        mask[idx] = True
    return mask


def train_agent(
    episodes: int = N_EPISODES,
    max_steps: int = MAX_STEPS,
    checkpoint: str | None = None,
    save_every: int = 100,
    best_checkpoint: str | None = None,
    load_path: str | None = None,
    agent_type: str = "qlearning",
    feature_fn=extract_state,
    curriculum: bool = False,
    easy_episodes: int = 200,
    medium_episodes: int = 200,
    medium_enemy_skip: int = 2,
    medium_spawn_mult: float = 0.5,
    fixed_round: bool = False,
    dqn_params: dict | None = None,
    no_progress_steps: int = 0,
    no_progress_penalty: float = 200.0,
) -> Agent:
    """
    Entraine un agent (Q-learning ou DQN).
    Options : charger un checkpoint, sauvegarder periodiquement.

    Retourne l'agent entraine.
    """
    env = QbertEnv(level=1)
    extractor = _build_extractor(agent_type)
    initial_state = env.reset()
    initial_features = _extract_features(feature_fn, extractor, initial_state, reset=True)
    state_dim = _infer_state_shape(initial_features)

    if load_path:
        print(f"Chargement du checkpoint depuis {load_path}...")
        agent = _load_agent(agent_type, load_path)
    else:
        agent = _create_agent(agent_type, len(ACTIONS), state_dim, dqn_params=dqn_params)

    best_reward = float("-inf")
    best_path = best_checkpoint or (f"{checkpoint}.best" if checkpoint else None)

    for ep in range(1, episodes + 1):
        if fixed_round:
            env = QbertEnv(level=1)
            extractor = _build_extractor(agent_type)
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
        s = _extract_features(feature_fn, extractor, state, reset=True)
        last_final = _count_final_cubes(state)
        no_progress_counter = 0

        done = False
        total_r = 0.0
        steps = 0

        while not done and steps < max_steps:
            valid_actions = _valid_action_indices(state, env.prev_qbert_pos)
            action_idx = agent.act(s, valid_actions=valid_actions)
            action_str = ACTIONS[action_idx]

            next_state, reward, done, info = env.step(action_str)
            s2 = _extract_features(feature_fn, extractor, next_state)

            if no_progress_steps > 0 and not done:
                current_final = _count_final_cubes(next_state)
                if current_final > last_final:
                    last_final = current_final
                    no_progress_counter = 0
                else:
                    no_progress_counter += 1
                if no_progress_counter >= no_progress_steps:
                    reward -= no_progress_penalty
                    done = True

            if isinstance(agent, DQNAgent):
                next_valid_mask = _valid_action_mask(next_state, env.prev_qbert_pos)
                agent.observe(s, action_idx, reward, s2, done, next_valid_mask)
            else:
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

        if best_path and total_r > best_reward:
            best_reward = total_r
            try:
                agent.save(best_path)
                print(
                    f"Best checkpoint sauvegardé: {best_path} "
                    f"(épisode {ep}, reward={total_r:.1f})"
                )
            except Exception as e:
                print(f"Erreur lors de la sauvegarde du best checkpoint : {e}")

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

def demo_live(agent: Agent, feature_fn, max_episodes: int | None = None) -> None:
    """
    Affiche Q*bert contrôlé par l'IA dans la fenêtre Pygame,
    sous forme d'une partie "classique" :
    - progression automatique round -> round -> niveau
    - 3 vies (config.START_LIVES)
    - arrêt sur GAME OVER (Enter pour relancer)

    max_episodes:
      - None : partie complète (jusqu'au game over)
      - int  : limite le nombre d'épisodes (un épisode = round terminé ou game over)
    """
    pygame.init()
    audio = AudioManager(
        enabled=config.AUDIO_ENABLED,
        music_volume=config.AUDIO_MUSIC_VOLUME,
        sfx_volume=config.AUDIO_SFX_VOLUME,
        game_over_delay_ms=config.AUDIO_GAME_OVER_DELAY_MS,
    )
    audio.load_default_assets()
    audio.start_music()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Q*bert – Agent IA")
    clock = pygame.time.Clock()

    agent_interval_ms = 200
    post_round_delay_ms = 900
    pygame.time.set_timer(ENEMY_EVENT, 0)
    pygame.time.set_timer(AGENT_EVENT, agent_interval_ms)

    env = QbertEnv(level=1)
    env.auto_update_enemies = True
    env.enemy_update_skip = 2
    extractor = FeatureExtractor() if isinstance(agent, DQNAgent) else None
    state = env.reset()
    view = PygameView(screen)

    def _reset_features(state_):
        if extractor is not None:
            return extractor.reset(state_)
        return feature_fn(state_)

    def _step_features(state_):
        if extractor is not None:
            return extractor.step(state_)
        return feature_fn(state_)

    features = _reset_features(state)

    running = True
    done = False
    done_since_ms: int | None = None
    done_sfx_played = False
    episodes_played = 0

    while running:
        # ---------- GESTION ÉVÈNEMENTS ----------
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                elif event.key == pygame.K_RETURN and done:
                    # Round terminé -> round suivant ; Game over -> nouvelle partie.
                    state = env.reset()
                    features = _reset_features(state)
                    done = False
                    done_since_ms = None
                    done_sfx_played = False
                    pygame.time.set_timer(ENEMY_EVENT, 0)
                    pygame.time.set_timer(AGENT_EVENT, agent_interval_ms)

            elif event.type == AGENT_EVENT and not done:
                valid_actions = _valid_action_indices(state, env.prev_qbert_pos)
                action_idx = agent.act(features, greedy=True, valid_actions=valid_actions)
                action_str = ACTIONS[action_idx]
                state, reward, done, info = env.step(action_str)
                features = _step_features(state)
                if done:
                    episodes_played += 1
                    done_since_ms = pygame.time.get_ticks()
                    if not done_sfx_played:
                        if state.game_over:
                            audio.stop_music()
                            audio.play_game_over_sequence()
                        elif state.round_complete:
                            audio.play_round_complete()
                        done_sfx_played = True
                    pygame.time.set_timer(ENEMY_EVENT, 0)
                    pygame.time.set_timer(AGENT_EVENT, 0)

        if done and done_since_ms is not None and state.round_complete and not state.game_over:
            if max_episodes is not None and episodes_played >= max_episodes:
                running = False
            elif pygame.time.get_ticks() - done_since_ms >= post_round_delay_ms:
                state = env.reset()
                features = _reset_features(state)
                done = False
                done_since_ms = None
                done_sfx_played = False
                pygame.time.set_timer(ENEMY_EVENT, 0)
                pygame.time.set_timer(AGENT_EVENT, agent_interval_ms)
                audio.start_music()

        # ---------- AFFICHAGE ----------
        audio.update()
        view.draw(state)
        clock.tick(FPS)

    pygame.quit()


def evaluate_agent(agent: Agent, feature_fn, episodes: int = 5, max_steps: int = MAX_STEPS) -> float:
    """Évalue l'agent en jouant quelques épisodes et retourne la récompense moyenne."""
    env = QbertEnv(level=1)
    extractor = FeatureExtractor() if isinstance(agent, DQNAgent) else None
    total_rewards = 0.0

    # Évaluation en mode greedy
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0

    for _ in range(episodes):
        state = env.reset()
        needs_reset = True
        done = False
        steps = 0
        ep_r = 0.0

        while not done and steps < max_steps:
            s = _extract_features(feature_fn, extractor, state, reset=needs_reset)
            needs_reset = False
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
    parser.add_argument(
        "--best-checkpoint",
        type=str,
        default=None,
        help="Chemin pour sauvegarder le meilleur checkpoint (par defaut: <checkpoint>.best).",
    )
    parser.add_argument("--load", type=str, default=None, help="Chemin vers un checkpoint préexistant à charger")
    parser.add_argument("--save-every", type=int, default=50, help="Sauvegarde checkpoint toutes les N épisodes (0 = jamais)")
    parser.add_argument("--eval-episodes", type=int, default=5, help="Nombre d'épisodes pour l'évaluation")
    parser.add_argument("--curriculum", choices=["on", "off"], default=None)
    parser.add_argument("--fixed-round", choices=["on", "off"], default=None)
    parser.add_argument("--easy-episodes", type=int, default=200)
    parser.add_argument("--medium-episodes", type=int, default=200)
    parser.add_argument("--medium-enemy-skip", type=int, default=2)
    parser.add_argument("--medium-spawn-mult", type=float, default=0.5)
    parser.add_argument(
        "--no-progress-steps",
        type=int,
        default=0,
        help="Nombre de steps sans nouveau cube finalise avant arret (0 = desactive).",
    )
    parser.add_argument(
        "--no-progress-penalty",
        type=float,
        default=200.0,
        help="Penalite appliquee si arret pour stagnation.",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epsilon-decay", type=float, default=2500.0)
    parser.add_argument("--epsilon-start", type=float, default=None)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--min-buffer-size", type=int, default=2_000)
    parser.add_argument("--target-update-every", type=int, default=1)
    parser.add_argument("--hidden-sizes", type=_parse_hidden_sizes, default=(128, 128))
    parser.add_argument("--reward-clip", type=float, default=None)
    parser.add_argument("--reward-scale", type=float, default=100.0)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Force le device pour DQN: cpu, cuda, mps (par defaut auto).",
    )

    args = parser.parse_args()

    agent = None

    feature_fn = _feature_fn(args.agent)
    use_curriculum = _flag(args.curriculum, args.agent == "dqn")
    use_fixed_round = _flag(args.fixed_round, args.agent == "dqn")

    epsilon_start = args.epsilon_start
    if epsilon_start is None:
        epsilon_start = 0.5 if args.load else 1.0
    epsilon_min = max(args.epsilon_min, 0.05)

    dqn_params = {
        "lr": args.lr,
        "epsilon": epsilon_start,
        "epsilon_decay": args.epsilon_decay,
        "epsilon_min": epsilon_min,
        "batch_size": args.batch_size,
        "buffer_size": args.buffer_size,
        "min_buffer_size": args.min_buffer_size,
        "target_update_every": args.target_update_every,
        "hidden_sizes": args.hidden_sizes,
        "device": args.device,
        "reward_clip": args.reward_clip,
        "reward_scale": args.reward_scale,
    }

    if args.mode in ("train", "train-demo"):
        print(f"Entraînement de l'agent {args.agent}...")
        agent = train_agent(
            episodes=args.episodes,
            max_steps=args.max_steps,
            checkpoint=args.checkpoint,
            save_every=args.save_every,
            best_checkpoint=args.best_checkpoint,
            load_path=args.load,
            agent_type=args.agent,
            feature_fn=feature_fn,
            curriculum=use_curriculum,
            easy_episodes=args.easy_episodes,
            medium_episodes=args.medium_episodes,
            medium_enemy_skip=args.medium_enemy_skip,
            medium_spawn_mult=args.medium_spawn_mult,
            fixed_round=use_fixed_round,
            dqn_params=dqn_params if args.agent == "dqn" else None,
            no_progress_steps=args.no_progress_steps,
            no_progress_penalty=args.no_progress_penalty,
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
    demo_max_episodes = 5 if args.mode == "train-demo" else None
    demo_live(agent, feature_fn, max_episodes=demo_max_episodes)


if __name__ == "__main__":
    main()
