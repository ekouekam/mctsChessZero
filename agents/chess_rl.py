# -*- coding: utf-8 -*-
import torch
import torch.optim as optim
import random
from collections import deque
from ..neural_network.chess_net import ChessNet
from ..mcts.engine import Engine
from ..game.board import Board

class ChessRL:
    def __init__(self, model_path=None, simulations=800):
        self.model = ChessNet()
        if model_path:
            self.model.load_state_dict(torch.load(model_path))
        self.mcts = Engine(self.model, simulations=simulations)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.memory = deque(maxlen=10000)

    def get_move(self, board):
        return self.mcts.search(board)

    def get_action_probs(self, board, temperature=0.1):
        return self.mcts.get_action_probs(board, temperature)

    def train_step(self, batch_size=32):
        if len(self.memory) < batch_size:
            return
        batch = random.sample(self.memory, batch_size)
        states, policies, values = zip(*batch)
        states = torch.stack(states)
        policies = torch.stack(policies)
        values = torch.stack(values)

        pred_policies, pred_values = self.model(states)
        policy_loss = -torch.mean(torch.sum(policies * pred_policies, dim=1))
        value_loss = torch.mean((values - pred_values.squeeze())**2)
        loss = policy_loss + value_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def save_model(self, path):
        torch.save(self.model.state_dict(), path)

    def load_model(self, path):
        self.model.load_state_dict(torch.load(path))
