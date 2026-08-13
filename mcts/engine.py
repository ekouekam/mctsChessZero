# -*- coding: utf-8 -*-
from .node import Node
from game.move_encoding import move_to_index, policy_vector_to_dict
import numpy as np

class Engine:
    def __init__(self, model, simulations=800):
        self.model = model
        self.simulations = simulations

    def search(self, board):
        root = Node(board.copy())
        for _ in range(self.simulations):
            node = root
            state = board.copy()
            path = []

            # Selection
            while not node.is_leaf():
                node = node.select_child()
                state.apply_move(node.move)
                path.append(node)

            # Expansion et évaluation
            if not state.is_terminal():
                # Obtenir les probabilités du réseau
                input_tensor = state.to_input()
                policy_probs, value = self.model.predict(input_tensor)
                # policy_probs est un vecteur numpy shape (4672,)
                # Convertir policy_probs en dict pour les coups légaux
                policy_flat = policy_probs.reshape(-1)
                # construire move_probs pour les coups légaux à partir du vecteur réseau
                legal_moves = state.get_legal_moves()
                move_probs = {}
                total = 0.0
                for move in legal_moves:
                    try:
                        idx = move_to_index(move)
                        p = float(policy_flat[idx])
                    except Exception:
                        p = 0.0
                    move_probs[move] = p
                    total += p
                # si tout à zéro (réseau donne 0 pour tous les coups ou mapping a échoué), fallback uniforme
                if total <= 0.0:
                    prob_per_move = 1.0 / len(legal_moves)
                    for move in legal_moves:
                        move_probs[move] = prob_per_move
                else:
                    # renormaliser
                    for move in move_probs:
                        move_probs[move] /= total

                node.expand(legal_moves, move_probs)
            else:
                # état terminal, on récupère la valeur (échec et mat ou pat)
                if state.is_checkmate():
                    value = -1.0  # celui qui vient de jouer a perdu
                else:
                    value = 0.0

            # Backpropagation
            for n in reversed(path):
                n.update(-value)  # car perspective changeante
                value = -value
            root.update(-value)  # pour le root aussi
        # Retourner le meilleur coup selon les visites
        best = root.best_child(temperature=0)
        return best.move

    def get_action_probs(self, board, temperature=0.1):
        """Retourne un dict {move: prob} basé sur les visites après recherche"""
        root = Node(board.copy())
        for _ in range(self.simulations):
            node = root
            state = board.copy()
            path = []
            while not node.is_leaf():
                node = node.select_child()
                state.apply_move(node.move)
                path.append(node)
            if not state.is_terminal():
                input_tensor = state.to_input()
                policy_probs, value = self.model.predict(input_tensor)
                # policy_probs est un vecteur numpy shape (4672,)
                policy_flat = policy_probs.reshape(-1)
                legal_moves = state.get_legal_moves()
                move_probs = {}
                total = 0.0
                for move in legal_moves:
                    try:
                        idx = move_to_index(move)
                        p = float(policy_flat[idx])
                    except Exception:
                        p = 0.0
                    move_probs[move] = p
                # si tout à zéro (réseau donne 0 pour tous les coups ou mapping a échoué), fallback uniforme
                total = sum(move_probs.values())
                if total <= 0.0:
                    prob_per_move = 1.0 / len(legal_moves)
                    for move in legal_moves:
                        move_probs[move] = prob_per_move
                else:
                    # renormaliser
                    for move in move_probs:
                        move_probs[move] /= total
                node.expand(legal_moves, move_probs)
            else:
                value = -1.0 if state.is_checkmate() else 0.0
            for n in reversed(path):
                n.update(-value)
                value = -value
            root.update(-value)
        # Calcul des probabilités à partir des visites
        probs = {}
        total_visits = sum(c.visits for c in root.children)
        if total_visits == 0:
            return {}
        for child in root.children:
            probs[child.move] = child.visits / total_visits
        return probs
