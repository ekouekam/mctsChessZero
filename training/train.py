# -*- coding: utf-8 -*-
import torch
import numpy as np
from collections import deque
from ..agents.chess_rl import ChessRL
from ..game.board import Board
from game.move_encoding import dict_to_policy_vector, move_to_index

def self_play(agent, num_games=1):
    """Joue une partie d'auto-jeu et retourne les exemples (état, politique, récompense)"""
    examples = []
    for _ in range(num_games):
        board = Board()
        states = []
        policies = []
        players = []

        while not board.is_terminal():
            state_tensor = board.to_input()
            probs = agent.get_action_probs(board, temperature=0.1)

            # Choisir un coup selon les probabilités
            moves = list(probs.keys())
            if not moves:
                break

            # np.random.choice ne peut pas gérer une liste de tuples de tuples
            # (moves) directement -> on tire un INDICE, puis on récupère le coup.
            probs_arr = np.array([probs[m] for m in moves], dtype=np.float64)
            probs_arr /= probs_arr.sum()  # sécurité anti-arrondi flottant
            move_idx = np.random.choice(len(moves), p=probs_arr)
            move = moves[move_idx]

            # Stocker l'état et la politique cible
            policy_target_vec = dict_to_policy_vector(probs)  # shape (4672,)
            policy_target = torch.from_numpy(policy_target_vec).float()

            states.append(state_tensor)
            policies.append(policy_target)
            players.append(board.current_player)

            board.apply_move(move)

        # Déterminer la valeur finale
        if board.is_checkmate():
            winner = 'black' if board.current_player == 'white' else 'white'
        else:
            winner = None

        # Créer les exemples avec valeur
        for i, state in enumerate(states):
            if winner is None:
                value = 0.0
            else:
                value = 1.0 if players[i] == winner else -1.0
            examples.append((state, policies[i], torch.tensor([value], dtype=torch.float32)))

    return examples

def train(agent, epochs=10, games_per_epoch=5, batch_size=32):
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        # Générer des données d'auto-jeu
        new_examples = self_play(agent, num_games=games_per_epoch)
        agent.memory.extend(new_examples)
        # Entraîner sur la mémoire
        losses = []
        for _ in range(10):  # plusieurs étapes d'entraînement par époque
            loss = agent.train_step(batch_size)
            if loss is not None:
                losses.append(loss)
        avg_loss = np.mean(losses) if losses else 0
        print(f"  Loss moyenne : {avg_loss:.4f}")
        # Sauvegarder le modèle périodiquement
        if (epoch+1) % 5 == 0:
            agent.save_model(f"model_epoch_{epoch+1}.pt")
    agent.save_model("final_model.pt")

if __name__ == "__main__":
    agent = ChessRL(simulations=200)  # moins de simulations pour l'entraînement
    train(agent, epochs=10, games_per_epoch=3, batch_size=16)
