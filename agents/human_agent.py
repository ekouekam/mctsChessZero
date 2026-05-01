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
                # Vérifier que le coup est légal (optionnel)
                legal = board.get_legal_moves()
                if (start, end) in legal:
                    return (start, end)
                else:
                    print("Coup invalide, réessayez.")
            except:
                print("Format invalide. Utilisez e2e4, etc.")
