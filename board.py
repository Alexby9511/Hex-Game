from __future__ import annotations


class HexBoard:
    def __init__(self, size: int):
        self.size = size
        self.board = [[0 for _ in range(size)] for _ in range(size)]

    def clone(self) -> "HexBoard":
        clone_board = HexBoard(self.size)
        clone_board.board = [row[:] for row in self.board]
        return clone_board

    def place_piece(self, row: int, col: int, player_id: int) -> bool:
        if not (0 <= row < self.size and 0 <= col < self.size):
            return False
        if self.board[row][col] != 0:
            return False
        if player_id not in (1, 2):
            return False

        self.board[row][col] = player_id
        return True

    def _neighbors(self, row: int, col: int):
        if row % 2 == 0:
            deltas = [(-1, -1), (-1, 0), (0, -1), (0, 1), (1, -1), (1, 0)]
        else:
            deltas = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, 0), (1, 1)]

        for dr, dc in deltas:
            nr, nc = row + dr, col + dc
            if 0 <= nr < self.size and 0 <= nc < self.size:
                yield nr, nc

    def check_connection(self, player_id: int) -> bool:
        if player_id not in (1, 2):
            return False

        seen = set()
        stack = []

        if player_id == 1:
            for row in range(self.size):
                if self.board[row][0] == 1:
                    stack.append((row, 0))
                    seen.add((row, 0))

            while stack:
                row, col = stack.pop()
                if col == self.size - 1:
                    return True
                for nr, nc in self._neighbors(row, col):
                    if self.board[nr][nc] == 1 and (nr, nc) not in seen:
                        seen.add((nr, nc))
                        stack.append((nr, nc))
        else:
            for col in range(self.size):
                if self.board[0][col] == 2:
                    stack.append((0, col))
                    seen.add((0, col))

            while stack:
                row, col = stack.pop()
                if row == self.size - 1:
                    return True
                for nr, nc in self._neighbors(row, col):
                    if self.board[nr][nc] == 2 and (nr, nc) not in seen:
                        seen.add((nr, nc))
                        stack.append((nr, nc))

        return False
