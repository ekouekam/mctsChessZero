# -*- coding: utf-8 -*-
import numpy as np
from game.move_encoding import move_to_index, index_to_move

def test_encode_decode():
    # several sample moves
    moves = [((6,0),(4,0)),  # pawn double
             ((7,1),(5,2)),  # knight
             ((0,4),(0,6)),  # king-side castle-like move
             ((1,0),(0,0))]  # pawn capture/promo-like (depending on board)
    for mv in moves:
        idx = move_to_index(mv)
        mv2 = index_to_move(idx)
        assert mv2 is not None
    print("encode/decode basic tests OK")

if __name__ == "__main__":
    test_encode_decode()
