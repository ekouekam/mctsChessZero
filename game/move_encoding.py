# -*- coding: utf-8 -*-
# Utilities to encode/decode moves to/from a flat policy index compatible
# with a (73 x 8 x 8) policy head per AlphaZero-like convention.
# Note: This encoding is a common approximation: 56 directional distances (8 dirs x 7 dist),
# 8 knight moves, remaining indices used for promotions.

import numpy as np

# 8 queen-like directions (N, NE, E, SE, S, SW, W, NW)
DIRS = [(-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1), (-1,-1)]
KNIGHT_OFFSETS = [(-2,-1),(-2,1),(2,-1),(2,1),(-1,-2),(-1,2),(1,-2),(1,2)]

PROMO_PIECES = {'q':0, 'r':1, 'b':2, 'n':3}  # simple mapping for promotions

PLANE_PER_FROM = 73
TOTAL_PLANES = 73 * 64  # 4672

def _in_bounds(r,c):
    return 0 <= r < 8 and 0 <= c < 8

def move_to_index(move):
    """
    move: ((r1,c1), (r2,c2)) or ((r1,c1),(r2,c2),'q') if promotion
    returns: index in [0, 4671]
    """
    if len(move) == 3:
        (r1,c1),(r2,c2),promo = move
    else:
        (r1,c1),(r2,c2) = move
        promo = None

    from_idx = r1*8 + c1
    dr = r2 - r1
    dc = c2 - c1

    # promotions (map to final promotion planes)
    if promo is not None:
        # map promotion to one of the last planes (64..72)
        promo_idx = PROMO_PIECES.get(promo, 0)
        local_plane = 56 + 8 + promo_idx  # 64..67 (we keep simple mapping)
        return from_idx * PLANE_PER_FROM + local_plane

    # knight moves
    for k, (kr,kc) in enumerate(KNIGHT_OFFSETS):
        if (dr,dc) == (kr,kc):
            local_plane = 56 + k  # 56..63
            return from_idx * PLANE_PER_FROM + local_plane

    # directional moves
    if dr == 0 and dc == 0:
        raise ValueError("Zero-length move")
    step_r = 0 if dr == 0 else (dr // abs(dr))
    step_c = 0 if dc == 0 else (dc // abs(dc))
    if (step_r, step_c) not in DIRS:
        # possibly a weird move (shouldn't happen)
        # fallback: treat as nearest direction
        # find best matching direction
        best = min(range(len(DIRS)), key=lambda i: (DIRS[i][0]-step_r)**2 + (DIRS[i][1]-step_c)**2)
        dir_idx = best
    else:
        dir_idx = DIRS.index((step_r, step_c))
    distance = max(abs(dr), abs(dc))
    if distance < 1 or distance > 7:
        # out of considered range (shouldn't happen), clamp
        distance = min(max(distance,1),7)
    local_plane = dir_idx * 7 + (distance - 1)  # 0..55
    return from_idx * PLANE_PER_FROM + local_plane

def index_to_move(index):
    """
    inverse of move_to_index.
    returns ((r1,c1),(r2,c2), promo_or_None)
    """
    from_idx = index // PLANE_PER_FROM
    local = index % PLANE_PER_FROM
    r1 = from_idx // 8
    c1 = from_idx % 8

    if local >= 64:
        promo_idx = local - 64
        promo = None
        for k,v in PROMO_PIECES.items():
            if v == promo_idx:
                promo = k
                break
        # we don't have capture info here; assume forward move (white->up, black->down unknown)
        # Try default forward (r1-1)
        r2 = r1 - 1 if _in_bounds(r1-1, c1) else r1
        c2 = c1
        return (r1,c1),(r2,c2),promo

    if local >= 56:
        knight_idx = local - 56
        kr,kc = KNIGHT_OFFSETS[knight_idx]
        r2 = r1 + kr
        c2 = c1 + kc
        return (r1,c1),(r2,c2),None

    dir_idx = local // 7
    dist = (local % 7) + 1
    dr,dc = DIRS[dir_idx]
    r2 = r1 + dr * dist
    c2 = c1 + dc * dist
    return (r1,c1),(r2,c2),None

def policy_vector_to_dict(policy_vector, board):
    """
    policy_vector: 1D numpy array length 4672 OR shape (73,8,8)
    board: Board instance (to get legal moves)
    returns dict {move: prob}
    """
    if policy_vector.ndim == 3:
        # (73,8,8)
        vec = policy_vector.reshape(-1)
    else:
        vec = policy_vector.reshape(-1)
    probs = {}
    legal = board.get_legal_moves()
    for mv in legal:
        # Note: board may not expose promotions explicitly; if your board uses promotions
        # include promo in mv as third element.
        try:
            idx = move_to_index(mv)
        except Exception:
            continue
        probs[mv] = float(vec[idx])
    # renormalize
    s = sum(probs.values())
    if s > 0:
        for k in probs:
            probs[k] /= s
    return probs

def dict_to_policy_vector(move_prob_dict):
    """
    returns numpy array shape (4672,) with probabilities placed at corresponding indices.
    """
    vec = np.zeros(TOTAL_PLANES, dtype=np.float32)
    for mv, p in move_prob_dict.items():
        idx = move_to_index(mv)
        vec[idx] = p
    # if using shape (73,8,8) reshape will be used by caller
    return vec
