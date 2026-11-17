# -*- coding: utf-8 -*-
from abc import ABC, abstractmethod
import copy

class Piece(ABC):
    def __init__(self, color, name):
        self.color = color
        self.name = name
        self.symbol = self._get_symbol()
        self.moved = False

    @abstractmethod
    def _get_symbol(self):
        pass

    @abstractmethod
    def get_legal_moves(self, position, board):
        pass

    def clone(self):
        return copy.deepcopy(self)

class King(Piece):
    def _get_symbol(self):
        return '♔' if self.color == 'white' else '♚'

    def get_legal_moves(self, position, board):
        x, y = position
        moves = []
        directions = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
        for dx, dy in directions:
            nx, ny = x+dx, y+dy
            if 0 <= nx < 8 and 0 <= ny < 8:
                target = board.get_piece((nx, ny))
                if not target or target.color != self.color:
                    moves.append((nx, ny))
        return moves

class Queen(Piece):
    def _get_symbol(self):
        return '♕' if self.color == 'white' else '♛'
    def get_legal_moves(self, position, board):
        return Rook(self.color, 'rook').get_legal_moves(position, board) + \
               Bishop(self.color, 'bishop').get_legal_moves(position, board)

class Rook(Piece):
    def _get_symbol(self):
        return '♖' if self.color == 'white' else '♜'
    def get_legal_moves(self, position, board):
        x, y = position
        moves = []
        directions = [(-1,0), (1,0), (0,-1), (0,1)]
        for dx, dy in directions:
            nx, ny = x+dx, y+dy
            while 0 <= nx < 8 and 0 <= ny < 8:
                target = board.get_piece((nx, ny))
                if not target:
                    moves.append((nx, ny))
                else:
                    if target.color != self.color:
                        moves.append((nx, ny))
                    break
                nx += dx
                ny += dy
        return moves

class Bishop(Piece):
    def _get_symbol(self):
        return '♗' if self.color == 'white' else '♝'
    def get_legal_moves(self, position, board):
        x, y = position
        moves = []
        directions = [(-1,-1), (-1,1), (1,-1), (1,1)]
        for dx, dy in directions:
            nx, ny = x+dx, y+dy
            while 0 <= nx < 8 and 0 <= ny < 8:
                target = board.get_piece((nx, ny))
                if not target:
                    moves.append((nx, ny))
                else:
                    if target.color != self.color:
                        moves.append((nx, ny))
                    break
                nx += dx
                ny += dy
        return moves

class Knight(Piece):
    def _get_symbol(self):
        return '♘' if self.color == 'white' else '♞'
    def get_legal_moves(self, position, board):
        x, y = position
        moves = []
        offsets = [(-2,-1), (-1,-2), (1,-2), (2,-1), (2,1), (1,2), (-1,2), (-2,1)]
        for dx, dy in offsets:
            nx, ny = x+dx, y+dy
            if 0 <= nx < 8 and 0 <= ny < 8:
                target = board.get_piece((nx, ny))
                if not target or target.color != self.color:
                    moves.append((nx, ny))
        return moves

class Pawn(Piece):
    def _get_symbol(self):
        return '♙' if self.color == 'white' else '♟'
    def get_legal_moves(self, position, board):
        x, y = position
        moves = []
        direction = -1 if self.color == 'white' else 1
        start_row = 6 if self.color == 'white' else 1

        if board.get_piece((x+direction, y)) is None:
            moves.append((x+direction, y))
            if x == start_row and board.get_piece((x+2*direction, y)) is None:
                moves.append((x+2*direction, y))

        for dy in [-1, 1]:
            if 0 <= y+dy < 8:
                target = board.get_piece((x+direction, y+dy))
                if target and target.color != self.color:
                    moves.append((x+direction, y+dy))

        if board.en_passant:
            ex, ey = board.en_passant
            if x == ex and abs(y - ey) == 1:
                moves.append((x+direction, ey))
        return moves
