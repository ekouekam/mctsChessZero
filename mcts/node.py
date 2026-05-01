# -*- coding: utf-8 -*-
import math
import numpy as np

class Node:
    def __init__(self, state, parent=None, move=None, prior=0.0):
        self.state = state          # objet Board
        self.parent = parent
        self.move = move
        self.children = []
        self.visits = 0
        self.value_sum = 0.0
        self.prior = prior

    def is_leaf(self):
        return len(self.children) == 0

    def value(self):
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits

    def ucb_score(self, c_puct=1.4):
        if self.visits == 0:
            return float('inf')
        # Q + U
        parent_visits = self.parent.visits if self.parent else 1
        return self.value() + c_puct * self.prior * math.sqrt(parent_visits) / (1 + self.visits)

    def select_child(self, c_puct=1.4):
        best_score = -float('inf')
        best_child = None
        for child in self.children:
            score = child.ucb_score(c_puct)
            if score > best_score:
                best_score = score
                best_child = child
        return best_child

    def expand(self, moves, policy_probs):
        """moves: liste de coups (start, end)
           policy_probs: dictionnaire {move: prob} ou liste de prob dans l'ordre des moves"""
        for move in moves:
            child_state = self.state.copy()
            child_state.apply_move(move)
            prob = policy_probs.get(move, 0.01)  # petite prob par défaut
            self.children.append(Node(child_state, parent=self, move=move, prior=prob))

    def update(self, value):
        self.visits += 1
        self.value_sum += value

    def best_child(self, temperature=0):
        if temperature == 0:
            # argmax des visites
            best = max(self.children, key=lambda c: c.visits)
            return best
        else:
            # échantillon pondéré par visits^(1/temp)
            visits = np.array([c.visits for c in self.children])
            probs = visits ** (1.0/temperature)
            probs /= probs.sum()
            idx = np.random.choice(len(self.children), p=probs)
            return self.children[idx]
