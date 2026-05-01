# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x += residual
        return F.relu(x)

class PolicyHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, 73, 1)  # 73 = 56+8+9? On garde 73 pour compatibilité AlphaZero
        self.log_softmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        batch_size = x.size(0)
        x = self.conv(x)
        x = x.view(batch_size, -1)
        return self.log_softmax(x)

class ValueHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, 1, 1)
        self.fc = nn.Linear(8*8, 128)
        self.fc2 = nn.Linear(128, 1)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc(x))
        x = self.fc2(x)
        return self.tanh(x)

class ChessNet(nn.Module):
    def __init__(self):
        super(ChessNet, self).__init__()
        self.conv1 = nn.Conv2d(20, 256, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(256)
        self.resblocks = nn.ModuleList([ResBlock(256) for _ in range(19)])
        self.policy_head = PolicyHead(256)
        self.value_head = ValueHead(256)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        for block in self.resblocks:
            x = block(x)
        policy = self.policy_head(x)
        value = self.value_head(x)
        return policy, value

    def predict(self, board_state):
        """board_state est un tensor (20,8,8) ou batch"""
        with torch.no_grad():
            if board_state.dim() == 3:
                board_state = board_state.unsqueeze(0)
            policy, value = self.forward(board_state)
            return policy[0].exp().cpu().numpy(), value[0].item()
