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
- par un **agent autonome** utilisant de l’**Intelligence Artificielle** (Q-learning).

Le jeu reprend les principaux éléments de la version originale :

- pyramide isométrique de **28 cubes** (7 rangées),
- niveaux et rounds avec **règles de couleurs évolutives**,
- ennemis classiques : **Coily** (serpent), **Ugg & Wrong-Way**, **Slick & Sam**, **boules rouges** et **boules vertes**,
- **disques** latéraux permettant d’échapper à Coily,
- système de score inspiré de la version arcade.

L’objectif est de développer une IA capable de compléter les niveaux de Q*bert en changeant la couleur de tous les cubes, tout en gérant correctement les différents types d’ennemis.

---

## 📁 Architecture du projet

```
qbert_project/
├── README.md
├── requirements.txt
├── src/
│   ├── main_human.py          # lancer le jeu contrôlé par un humain
│   ├── main_agent.py          # lancer l’agent IA
│   ├── config.py              # paramètres globaux (jeu + IA)
│   │
│   ├── game/
│   │   ├── constants.py       # constantes graphiques et jeu
│   │   ├── geometry.py        # conversion coordonnées logiques → écran
│   │   ├── state.py           # représentation abstraite du GameState
│   │   ├── entities.py        # Qbert, ennemis, disques
│   │   ├── environment.py     # environnement IA (reset(), step(), ...)
│   │   └── pygame_view.py     # affichage Pygame
│   │
│   ├── ai/
│   │   ├── agent_base.py      # classe abstraite Agent
│   │   ├── features.py        # extraction d'états pour le Q-learning
│   │   └── qlearning_agent.py # agent IA principal (Q-learning)
│   │
│   └── utils/
│       ├── logger.py
│       └── replay_saver.py
│
└── tests/
```

---

## 🧠 Méthode d’IA utilisée : Q-learning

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


### ⚙️ Algorithme

---

## ▶️ Lancer le projet

### 1. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 2. Lancer le jeu en mode humain

```bash
python src/main_human.py
```

Contrôles par défaut :

- `Z` → up-left  
- `E` → up-right  
- `S` → down-left  
- `D` → down-right  
- `Q` → quitter  

### 3. Lancer l’agent IA

```bash
python src/main_agent.py
```

Ce script :

1. entraîne l’agent (plusieurs épisodes),
2. lance une démonstration avec affichage.

---


## 📈 Résultats


## 🚀 Améliorations possibles


## 📚 Références



