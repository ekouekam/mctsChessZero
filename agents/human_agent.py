# -*- coding: utf-8 -*-
class HumanAgent:
    def get_move(self, board):
        while True:
            try:
                move_str = input("Entrez votre coup (ex: e2e4) : ")
                start_col = ord(move_str[0]) - ord('a')
                start_row = 8 - int(move_str[1])
                end_col = ord(move_str[2]) - ord('a')
                end_row = 8 - int(move_str[3])
                start = (start_row, start_col)
                end = (end_row, end_col)
                # Coup de promotion optionnel, ex: "e7e8q" (défaut: dame)
                promo = move_str[4].lower() if len(move_str) >= 5 else None

                legal = board.get_legal_moves()
                # Coup "normal" (pas de promotion)
                if (start, end) in legal:
                    return (start, end)
                # Coups de promotion : désormais renvoyés explicitement comme
                # ((start),(end),'q'/'r'/'b'/'n') par Board.get_legal_moves
                promo_moves = {mv[2]: mv for mv in legal
                               if len(mv) == 3 and mv[0] == start and mv[1] == end}
                if promo_moves:
                    return promo_moves.get(promo, promo_moves.get('q', next(iter(promo_moves.values()))))
                print("Coup invalide, réessayez.")
            except:
                print("Format invalide. Utilisez e2e4, etc.")
