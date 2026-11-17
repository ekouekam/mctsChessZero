# -*- coding: utf-8 -*-
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from game.board import Board

def test_initial_board():
    b = Board()
    assert b.get_piece((7,4)).name == 'king'   # roi blanc
    assert b.get_piece((0,4)).name == 'king'   # roi noir
    assert b.get_piece((6,0)).name == 'pawn'
    assert b.get_piece((1,7)).name == 'pawn'
    print("Initial board OK")

def test_move():
    b = Board()
    move = ((6,4), (5,4))  # e2-e4
    b.apply_move(move)
    assert b.get_piece((5,4)) is not None
    assert b.get_piece((6,4)) is None
    assert b.current_player == 'black'
    print("Move OK")

if __name__ == "__main__":
    test_initial_board()
    test_move()
