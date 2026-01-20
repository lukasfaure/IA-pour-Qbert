# 🎮 Projet IA – Agent pour Q*bert  
**TELECOM Nancy – FISE 2A – 2025-2026**

---

## 👥 Équipe

- **Siccardi Clément**  : clement.siccardi@telecomnancy.eu
- **Lukas Fauré**  : lukas.faure@telecomnancy.eu
- **Mirwasser Nina** : nina.mirwasser@telecomnancy.eu

---

## 📌 Description

Ce projet consiste à implémenter une version du jeu d’arcade **Q*bert** (1982), jouable :

- par un **humain** via le clavier,
- par un **agent autonome** utilisant de l’**Intelligence Artificielle**.

Le jeu reprend les principaux éléments de la version originale :

- pyramide isométrique de **28 cubes** (7 rangées),
- niveaux et rounds avec **règles de couleurs évolutives**,
- ennemis classiques : **Coily** (serpent), **Ugg & Wrong-Way**, **Slick & Sam**, **boules rouges** et **boules vertes**,
- **disques** latéraux permettant d’échapper à Coily,
- système de score inspiré de la version arcade.

L’objectif est de développer une IA capable de compléter les niveaux de Q*bert en changeant la couleur de tous les cubes, tout en gérant correctement les différents types d’ennemis.

---

## 📁 Architecture du projet

Arborescence (simplifiée) :

```
.
├── assets/
│   └── audio/               # musiques/SFX (mp3)
├── checkpoints/             # checkpoints d'agents (exemples fournis)
├── documents/               # diapo + docs (DQN.md, PDF)
├── src/
│   ├── main_humain.py       # lancer le jeu contrôlé par un humain
│   ├── main_agent.py        # CLI IA (train/demo/eval)
│   ├── config.py            # paramètres globaux (jeu + audio)
│   ├── game/
│   │   ├── audio.py          # gestion audio (musique + SFX)
│   │   ├── constants.py      # constantes (couleurs, tailles, états)
│   │   ├── geometry.py       # conversion coordonnées logiques → écran
│   │   ├── state.py          # GameState (grille, entités, flags)
│   │   ├── environment.py    # environnement RL (reset(), step(), rewards)
│   │   └── pygame_view.py    # affichage Pygame (rendu)
│   ├── ai/
│   │   ├── agent_base.py     # interface Agent
│   │   ├── features.py       # features (tabulaire + DQN)
│   │   ├── qlearning_agent.py # Q-learning tabulaire (pickle)
│   │   └── dqn_agent.py      # DQN (torch)
└── tests/                    # tests unitaires (pytest)
```

---

## 🧠 Méthodes d’IA utilisées : Q-learning + Deep Q-Network (DQN)

### 🏗 Représentation de l’état

L’état est compressé pour éviter une explosion combinatoire :

- position de Q*bert `(row, col)`,
- nombre de cubes colorés,
- distance discrétisée à l’ennemi (proche, moyen, loin).

### 🎯 Actions possibles

- `up_left`
- `up_right`
- `down_left`
- `down_right`

### 🎁 Récompenses

Les récompenses/shaping sont définies dans `src/game/environment.py` (bonus progression, pénalités chutes/collisions, bonus round, etc.).

### ⚙️ Algorithmes

- **Q-learning tabulaire** : mise à jour off-policy, stratégie epsilon-greedy.
- **DQN** : réseau de neurones (MLP), replay buffer, réseau cible, etat riche (grille + entites).

---

## ▶️ Lancer le projet

### 1. Installer les dépendances

```bash
python3 -m pip install -r requirements.txt
```

Remarque : l’agent DQN nécessite `torch` (inclus dans `requirements.txt`). Sur certains OS,
il peut être nécessaire d’installer une version spécifique (CPU/GPU).

### 2. Lancer le jeu en mode humain

```bash
python3 src/main_humain.py
```

Contrôles par défaut :

- `Z` → up-left  
- `E` → up-right  
- `S` → down-left  
- `D` → down-right  
- `Q` → quitter  
- `Enter` → relancer après round/game over

### 3. Lancer l’agent IA

```bash
python3 src/main_agent.py
```

Choisir l’agent :

```bash
# Q-learning (par défaut)
python3 src/main_agent.py --agent qlearning

# DQN (deep learning)
python3 src/main_agent.py --agent dqn --episodes 500
```

Ce script :

1. entraîne l’agent (plusieurs épisodes),
2. lance une démonstration avec affichage.

---

## 🤖 Modes `main_agent.py`

Le CLI supporte 4 modes : `train`, `train-demo` (par défaut), `demo`, `eval`.

Exemples :

```bash
# Entraîner + démo
python3 src/main_agent.py --agent dqn --mode train-demo --episodes 2000 --checkpoint checkpoints/dqn_run.pt

# Démo depuis un checkpoint existant (obligatoire)
python3 src/main_agent.py --agent dqn --mode demo --load checkpoints/dqn_speedrun.pt.best

# Évaluation (sans fenêtre Pygame)
python3 src/main_agent.py --agent dqn --mode eval --load checkpoints/dqn_speedrun.pt.best --eval-episodes 5
```

Pour les détails DQN (état, dueling/double DQN, PER, curriculum, masques d’actions), voir `documents/DQN.md`.

---

## 🔊 Audio

Les fichiers audio `.mp3` sont dans `assets/audio/` (voir `assets/audio/README.md`).

- Musique de fond : `background.mp3` (loop)
- Fin de round : `round_complete.mp3`
- Game over : `over2.mp3` puis `game_over.mp3`

Réglages dans `src/config.py` :
- `AUDIO_ENABLED`
- `AUDIO_MUSIC_VOLUME`, `AUDIO_SFX_VOLUME`
- `AUDIO_GAME_OVER_DELAY_MS`

---

## ✅ Tests

Les tests sont dans `tests/` (pytest) :

```bash
python3 -m pip install pytest
python3 -m pytest -q
```


## 📈 Résultats

En s’appuyant sur notre protocole d’évaluation (mode greedy `ε = 0` sur plusieurs épisodes), l’agent **DQN** atteint en moyenne **~3 rounds complétés**.

Constats qualitatifs observés en démo :
- le DQN généralise mieux que la baseline tabulaire dans les situations complexes,
- l’agent couvre la pyramide de façon plus systématique,
- l’agent utilise les **disques** pour se repositionner, et peut parfois **piéger Coily**.

## 🚀 Améliorations possibles

Pistes identifiées :
- tester des méthodes **actor-critic** (ex : PPO, A2C) pour comparer à DQN,
- enrichir l’**input tensor** avec des canaux plus spécifiques (par type d’ennemi, états plus fins des cubes),
- élargir l’entraînement à davantage de niveaux/variantes (plus de diversité, plus de compute et de tuning).

## 📚 Références

- Mnih et al., “Human-level control through deep reinforcement learning”, Nature (2015). (DQN)
- van Hasselt et al., “Deep Reinforcement Learning with Double Q-learning”, AAAI (2016). (Double DQN)
- Wang et al., “Dueling Network Architectures for Deep Reinforcement Learning”, ICML (2016). (Dueling)
- Schaul et al., “Prioritized Experience Replay”, ICLR (2016). (PER)
- Ng et al., “Policy invariance under reward transformations: Theory and application to reward shaping”, ICML (1999). (Potential-based shaping)
- Docs projet : `documents/DQN.md`, `documents/Q-Bert.pdf`
