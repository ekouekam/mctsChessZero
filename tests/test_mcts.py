# -*- coding: utf-8 -*-
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from game.board import Board
from mcts.engine import Engine
from neural_network.chess_net import ChessNet

def test_mcts_creation():
    model = ChessNet()
    engine = Engine(model, simulations=10)
    board = Board()
    move = engine.search(board)
    # Vérifier que move est un tuple de deux tuples
    assert isinstance(move, tuple) and len(move) == 2
    print("MCTS creation OK")

if __name__ == "__main__":
    test_mcts_creation()
