===========================================================
CHESS ALPHAZERO-LIKE AI - PROJET OPEN SOURCE
===========================================================

Auteur : Elvis Kouekam
Description : Moteur d'échecs IA utilisant l'apprentissage par renforcement,
              réseau de neurones (ChessNET de PyTorch) et MCTS (Monte Carlo Tree Search).
              Inspiré d'AlphaZero.

Architecture :
- game/ : représentation de l'échiquier et des pièces
- agents/ : agent RL (ChessRL) et agent humain
- mcts/ : implémentation de MCTS (Engine + Node)
- neural_network/ : réseau de neurones ChessNet
- training/ : boucle d'entraînement par auto-jeu
- tests/ : tests unitaires

Installation :
1. Créer un environnement virtuel (conda ou venv)
2. Installer les dépendances :
   pip install -r requirements.txt
   ou
   conda env create -f environment.yml

Utilisation :
- Jouer une partie contre l'IA :
  python -m agents.chess_rl (à compléter)
- Lancer l'entraînement :
  python -m training.train

Remarque : Le code est fourni à titre éducatif. Des améliorations sont possibles
(meilleure gestion des règles spéciales, optimisation des performances).
