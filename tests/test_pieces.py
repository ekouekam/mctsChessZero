# -*- coding: utf-8 -*-
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from game.board import Board

def test_pawn_moves():
    b = Board()
    # Pion blanc en e2 (6,4)
    start = (6,4)
    moves = b.get_piece(start).get_legal_moves(start, b)
    # Normalement peut avancer en (5,4) et (4,4)
    assert (5,4) in moves
    assert (4,4) in moves
    # Pas de capture
    assert (5,5) not in moves
    print("Test pawn moves OK")

if __name__ == "__main__":
    test_pawn_moves()
