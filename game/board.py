# -*- coding: utf-8 -*-
import torch
import copy
import numpy as np
from .pieces import King, Queen, Rook, Bishop, Knight, Pawn

class Board:
    def __init__(self):
        self.grid = np.empty((8,8), dtype=object)
        self.current_player = 'white'
        self.history = []
        self.en_passant = None
        self.castling_rights = {'white': {'kingside': True, 'queenside': True},
                                'black': {'kingside': True, 'queenside': True}}
        self._init_pieces()

    def _init_pieces(self):
        # Pawns
        for i in range(8):
            self.grid[1][i] = Pawn('black', 'pawn')
            self.grid[6][i] = Pawn('white', 'pawn')
        # Major pieces
        pieces = [Rook, Knight, Bishop, Queen, King, Bishop, Knight, Rook]
        for i, piece_class in enumerate(pieces):
            self.grid[0][i] = piece_class('black', piece_class.__name__.lower())
            self.grid[7][i] = piece_class('white', piece_class.__name__.lower())

    def get_piece(self, position):
        x, y = position
        return self.grid[x][y]

    def apply_move(self, move):
        # move can be ((r1,c1),(r2,c2)) or ((r1,c1),(r2,c2),promo) where
        # promo is one of 'q','r','b','n'.
        if len(move) == 3:
            start, end, promo = move
        else:
            start, end = move
            promo = None
        piece = self.grid[start[0]][start[1]]
        if piece is None:
            raise ValueError("No piece at start position")

        # Save state
        self.history.append({
            'grid': copy.deepcopy(self.grid),
            'castling': copy.deepcopy(self.castling_rights),
            'en_passant': self.en_passant,
            'current_player': self.current_player
        })

        # Handle special moves
        self._handle_castling((start, end), piece)
        self._handle_en_passant((start, end), piece)

        # Update castling rights
        if piece.name == 'king':
            self.castling_rights[piece.color] = {'kingside': False, 'queenside': False}
        elif piece.name == 'rook':
            if start == (7,0) or start == (0,0):
                self.castling_rights[piece.color]['queenside'] = False
            elif start == (7,7) or start == (0,7):
                self.castling_rights[piece.color]['kingside'] = False

        # Execute move
        self.grid[end[0]][end[1]] = piece
        self.grid[start[0]][start[1]] = None
        piece.moved = True

        # Handle promotion *after* the piece has actually landed on the
        # destination square, otherwise the promoted piece gets immediately
        # overwritten by the line above.
        self._handle_promotion(end, piece, promo)

        # Update en passant target
        self.en_passant = None
        if piece.name == 'pawn' and abs(start[0] - end[0]) == 2:
            self.en_passant = ((start[0] + end[0])//2, start[1])

        self.current_player = 'black' if self.current_player == 'white' else 'white'

    def _handle_castling(self, move, piece):
        # Simplifié : on vérifiera plus tard si le roi se déplace de deux cases
        start, end = move
        if piece.name == 'king' and abs(start[1] - end[1]) == 2:
            # Déplacement de la tour
            if end[1] > start[1]:  # petit roque
                rook_start = (start[0], 7)
                rook_end = (start[0], 5)
            else:  # grand roque
                rook_start = (start[0], 0)
                rook_end = (start[0], 3)
            rook = self.grid[rook_start[0]][rook_start[1]]
            self.grid[rook_end[0]][rook_end[1]] = rook
            self.grid[rook_start[0]][rook_start[1]] = None
            rook.moved = True

    def _handle_en_passant(self, move, piece):
        start, end = move
        if piece.name == 'pawn' and self.en_passant and end == self.en_passant:
            # Capture du pion en passant
            capture_x = start[0]
            capture_y = end[1]
            self.grid[capture_x][capture_y] = None

    # Mapping used by get_legal_moves / apply_move / move_encoding to keep
    # the promotion letter convention ('q','r','b','n') consistent everywhere.
    PROMOTION_PIECES = {'q': Queen, 'r': Rook, 'b': Bishop, 'n': Knight}

    def _handle_promotion(self, position, piece, promo=None):
        x, y = position
        if piece.name == 'pawn' and (x == 0 or x == 7):
            # 'q' (dame) par défaut si aucun choix n'est fourni, mais on
            # honore désormais le choix explicite (r/b/n) transmis par
            # get_legal_moves / apply_move.
            piece_class = self.PROMOTION_PIECES.get(promo, Queen)
            self.grid[x][y] = piece_class(piece.color, piece_class.__name__.lower())

    def get_legal_moves(self, color=None):
        if color is None:
            color = self.current_player
        moves = []
        for i in range(8):
            for j in range(8):
                piece = self.grid[i][j]
                if piece and piece.color == color:
                    start = (i, j)
                    for end in piece.get_legal_moves(start, self):
                        # Vérifier que le mouvement ne met pas son propre roi en échec.
                        # La sécurité du coup ne dépend pas de la pièce de promotion
                        # choisie, donc on la teste une seule fois sur (start, end).
                        if not self.is_move_safe(start, end, color):
                            continue
                        if piece.name == 'pawn' and end[0] in (0, 7):
                            # Promotion : on énumère explicitement les 4 choix
                            # possibles au lieu de retourner un simple (start, end),
                            # afin que move_encoding.move_to_index puisse mapper
                            # chaque promotion vers son propre index de policy.
                            for promo in self.PROMOTION_PIECES:
                                moves.append((start, end, promo))
                        else:
                            moves.append((start, end))
        return moves

    def is_move_safe(self, start, end, color):
        # Simule le mouvement et vérifie si le roi est attaqué
        board_copy = self.copy()
        board_copy.apply_move((start, end))
        return not board_copy.is_check(color)

    def is_check(self, color):
        # Trouve la position du roi
        king_pos = None
        for i in range(8):
            for j in range(8):
                piece = self.grid[i][j]
                if piece and piece.name == 'king' and piece.color == color:
                    king_pos = (i,j)
                    break
            if king_pos:
                break
        if not king_pos:
            return False
        # Vérifie si une pièce adverse peut capturer le roi
        opponent = 'black' if color == 'white' else 'white'
        for i in range(8):
            for j in range(8):
                piece = self.grid[i][j]
                if piece and piece.color == opponent:
                    if king_pos in piece.get_legal_moves((i,j), self):
                        return True
        return False

    def is_checkmate(self, color=None):
        if color is None:
            color = self.current_player
        if not self.is_check(color):
            return False
        moves = self.get_legal_moves(color)
        return len(moves) == 0

    def is_stalemate(self, color=None):
        if color is None:
            color = self.current_player
        if self.is_check(color):
            return False
        moves = self.get_legal_moves(color)
        return len(moves) == 0

    def is_terminal(self):
        return self.is_checkmate() or self.is_stalemate()

    def copy(self):
        return copy.deepcopy(self)

    def __str__(self):
        s = "  a  b  c d  e  f g  h\n"
        for i in range(8):
            s += str(8-i) + " "
            for j in range(8):
                p = self.grid[i][j]
                s += (p.symbol if p else '⬚') + " "
            s += str(8-i) + "\n"
        s += "  a  b  c d  e  f g  h"
        return s

    def to_input(self):
        """Convertit l'état du board en tenseur (20,8,8) pour le rÃ©seau"""
        tensor = np.zeros((20, 8, 8), dtype=np.float32)
        # 2 couleurs * 6 types = 12 canaux pour les pièces
        # 1 canal pour les répétitions? 1 canal pour le total de coups? etc.
        # Simplification: 12 canaux pour les pièces + 8 canaux pour les coups spéciaux
        piece_to_idx = {'pawn':0, 'knight':1, 'bishop':2, 'rook':3, 'queen':4, 'king':5}
        for i in range(8):
            for j in range(8):
                piece = self.grid[i][j]
                if piece:
                    idx = piece_to_idx[piece.name]
                    if piece.color == 'white':
                        channel = idx
                    else:
                        channel = 6 + idx
                    tensor[channel, i, j] = 1.0
        # Canal pour le joueur courant (blanc=1, noir=0)
        tensor[12, :, :] = 1.0 if self.current_player == 'white' else 0.0
        # Canal pour les droits de roque (4 canaux)
        tensor[13, :, :] = 1.0 if self.castling_rights['white']['kingside'] else 0.0
        tensor[14, :, :] = 1.0 if self.castling_rights['white']['queenside'] else 0.0
        tensor[15, :, :] = 1.0 if self.castling_rights['black']['kingside'] else 0.0
        tensor[16, :, :] = 1.0 if self.castling_rights['black']['queenside'] else 0.0
        # En passant (1 canal)
        if self.en_passant:
            x,y = self.en_passant
            tensor[17, x, y] = 1.0
        # Nombre de coups sans capture ni pion (simplifié)
        tensor[18, :, :] = 0.0
        tensor[19, :, :] = 0.0
        return torch.tensor(tensor, dtype=torch.float32)
