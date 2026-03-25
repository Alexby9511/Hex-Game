from __future__ import annotations

from heapq import heappop, heappush
from math import inf
from time import perf_counter
from typing import Iterable

from player import Player
from board import HexBoard


class SmartPlayer(Player):
    def __init__(self, player_id: int):
        super().__init__(player_id)
        self.opponent_id = 2 if player_id == 1 else 1
        self.max_time_budget = 4.7
        self.win_score = 1_000_000.0
        self._tt: dict[tuple[tuple[tuple[int, ...], ...], int, int], float] = {}
        self._distance_cache: dict[tuple[tuple[tuple[int, ...], ...], int], float] = {}

    def play(self, board: HexBoard) -> tuple:
        grid = self._extract_grid(board)
        size = len(grid)
        if size == 0:
            return (0, 0)

        empties = [(r, c) for r in range(size) for c in range(size) if grid[r][c] == 0]
        if not empties:
            return (0, 0)

        deadline = perf_counter() + self._time_budget_for(size, len(empties))
        self._tt = {}
        self._distance_cache = {}

        fallback = self._fallback_move(empties, size)

        win_now = self._find_immediate_win(grid, self.player_id, empties, deadline)
        if win_now is not None:
            return win_now

        block_now = self._find_immediate_win(grid, self.opponent_id, empties, deadline)
        if block_now is not None:
            return block_now

        root_moves = self._candidate_moves(
            grid=grid,
            current_player=self.player_id,
            depth=0,
            deadline=deadline,
            candidate_pool=empties,
        )
        if not root_moves:
            return fallback

        root_moves = self._defensive_filter(grid, root_moves, deadline)
        if not root_moves:
            return fallback

        best_move = root_moves[0]
        max_depth = self._max_depth_for(size, len(empties))

        depth = 1
        while depth <= max_depth:
            if perf_counter() >= deadline:
                break

            local_best_move = best_move
            local_best_score = -inf
            alpha = -inf
            beta = inf
            scored_root: list[tuple[tuple[int, int], float]] = []

            try:
                for row, col in root_moves:
                    self._check_timeout(deadline)
                    grid[row][col] = self.player_id

                    if self._has_connection(grid, self.player_id):
                        score = self.win_score + depth
                    else:
                        score = self._minimax(
                            grid=grid,
                            depth=depth - 1,
                            alpha=alpha,
                            beta=beta,
                            current_player=self.opponent_id,
                            deadline=deadline,
                        )

                        own_forcing = self._forcing_wins_level(
                            grid=grid,
                            player_id=self.player_id,
                            deadline=deadline,
                            stop_at=2,
                        )
                        opp_forcing = self._forcing_wins_level(
                            grid=grid,
                            player_id=self.opponent_id,
                            deadline=deadline,
                            stop_at=3,
                        )
                        score += own_forcing * 140.0
                        score -= opp_forcing * 260.0
                        if opp_forcing >= 2:
                            score -= self.win_score * 0.3

                    grid[row][col] = 0
                    scored_root.append(((row, col), score))

                    if score > local_best_score:
                        local_best_score = score
                        local_best_move = (row, col)

                    if score > alpha:
                        alpha = score

                if scored_root:
                    scored_root.sort(key=lambda item: item[1], reverse=True)
                    root_moves = [move for move, _ in scored_root]
                    best_move = local_best_move

                depth += 1
            except TimeoutError:
                break

        return best_move

    def _minimax(
        self,
        grid: list[list[int]],
        depth: int,
        alpha: float,
        beta: float,
        current_player: int,
        deadline: float,
    ) -> float:
        self._check_timeout(deadline)

        key = (self._grid_key(grid), current_player, depth)
        cached = self._tt.get(key)
        if cached is not None:
            return cached

        if self._has_connection(grid, self.player_id):
            value = self.win_score + depth
            self._tt[key] = value
            return value
        if self._has_connection(grid, self.opponent_id):
            value = -self.win_score - depth
            self._tt[key] = value
            return value

        empties_count = sum(1 for row in grid for cell in row if cell == 0)
        if depth == 0 or empties_count == 0:
            value = self._evaluate_board(grid)
            self._tt[key] = value
            return value

        moves = self._candidate_moves(
            grid=grid,
            current_player=current_player,
            depth=depth,
            deadline=deadline,
            candidate_pool=None,
        )
        if not moves:
            value = self._evaluate_board(grid)
            self._tt[key] = value
            return value

        if current_player == self.player_id:
            value = -inf
            for row, col in moves:
                self._check_timeout(deadline)
                grid[row][col] = current_player
                score = self._minimax(
                    grid=grid,
                    depth=depth - 1,
                    alpha=alpha,
                    beta=beta,
                    current_player=self.opponent_id,
                    deadline=deadline,
                )
                grid[row][col] = 0

                if score > value:
                    value = score
                if value > alpha:
                    alpha = value
                if alpha >= beta:
                    break

            self._tt[key] = value
            return value

        value = inf
        for row, col in moves:
            self._check_timeout(deadline)
            grid[row][col] = current_player
            score = self._minimax(
                grid=grid,
                depth=depth - 1,
                alpha=alpha,
                beta=beta,
                current_player=self.player_id,
                deadline=deadline,
            )
            grid[row][col] = 0

            if score < value:
                value = score
            if value < beta:
                beta = value
            if alpha >= beta:
                break

        self._tt[key] = value
        return value

    def _candidate_moves(
        self,
        grid: list[list[int]],
        current_player: int,
        depth: int,
        deadline: float,
        candidate_pool: list[tuple[int, int]] | None,
    ) -> list[tuple[int, int]]:
        size = len(grid)

        if candidate_pool is None:
            frontier = self._frontier_moves(grid)
            candidates = set(frontier)

            if depth <= 1:
                for cell in self._critical_path_cells(grid, self.player_id, limit=max(8, size)):
                    candidates.add(cell)
                for cell in self._critical_path_cells(grid, self.opponent_id, limit=max(8, size)):
                    candidates.add(cell)

            if not candidates:
                candidates = {(r, c) for r in range(size) for c in range(size) if grid[r][c] == 0}

            pool = list(candidates)
        else:
            pool = list(candidate_pool)

        if not pool:
            return []

        width = self._search_width(size=size, empties=len(pool), depth=depth)
        ranked = self._rank_moves(grid, pool, current_player, deadline, limit=width)
        return [move for move, _ in ranked]

    def _rank_moves(
        self,
        grid: list[list[int]],
        moves: list[tuple[int, int]],
        player_id: int,
        deadline: float,
        limit: int,
    ) -> list[tuple[tuple[int, int], float]]:
        scored: list[tuple[tuple[int, int], float]] = []
        opponent = 2 if player_id == 1 else 1

        for row, col in moves:
            if perf_counter() >= deadline:
                break
            if grid[row][col] != 0:
                continue

            grid[row][col] = player_id

            if self._has_connection(grid, player_id):
                score = self.win_score * 0.5
            else:
                local = self._local_delta(grid, row, col, player_id)
                my_dist = self._connection_distance(grid, player_id)
                opp_dist = self._connection_distance(grid, opponent)
                if my_dist == inf:
                    my_dist = 10_000
                if opp_dist == inf:
                    opp_dist = 10_000

                progress = self._axis_progress(row, col, len(grid), player_id)
                score = (opp_dist - my_dist) * 11.0 + local * 3.2 + progress * 1.5

            grid[row][col] = 0
            scored.append(((row, col), score))

        if not scored:
            return []

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: min(limit, len(scored))]

    def _evaluate_board(self, grid: list[list[int]]) -> float:
        my_dist = self._connection_distance(grid, self.player_id)
        opp_dist = self._connection_distance(grid, self.opponent_id)

        if my_dist == inf:
            my_dist = 10_000
        if opp_dist == inf:
            opp_dist = 10_000

        my_span = self._best_span(grid, self.player_id)
        opp_span = self._best_span(grid, self.opponent_id)

        my_strength = self._group_strength(grid, self.player_id)
        opp_strength = self._group_strength(grid, self.opponent_id)

        score = (opp_dist - my_dist) * 18.0
        score += (my_span - opp_span) * 4.0
        score += (my_strength - opp_strength) * 0.8

        return score

    def _find_immediate_win(
        self,
        grid: list[list[int]],
        player_id: int,
        moves: list[tuple[int, int]],
        deadline: float,
    ) -> tuple[int, int] | None:
        for row, col in moves:
            if perf_counter() >= deadline:
                break
            if grid[row][col] != 0:
                continue
            grid[row][col] = player_id
            won = self._has_connection(grid, player_id)
            grid[row][col] = 0
            if won:
                return (row, col)
        return None

    def _defensive_filter(
        self,
        grid: list[list[int]],
        moves: list[tuple[int, int]],
        deadline: float,
    ) -> list[tuple[int, int]]:
        ranked: list[tuple[tuple[int, int], int]] = []

        for row, col in moves:
            if perf_counter() >= deadline:
                break
            if grid[row][col] != 0:
                continue

            grid[row][col] = self.player_id
            danger = self._forcing_wins_level(
                grid=grid,
                player_id=self.opponent_id,
                deadline=deadline,
                stop_at=2,
            )
            grid[row][col] = 0
            ranked.append(((row, col), danger))

        if not ranked:
            return moves

        min_danger = min(level for _, level in ranked)
        safe_moves = [move for move, level in ranked if level == min_danger]
        return safe_moves if safe_moves else moves

    def _forcing_wins_level(
        self,
        grid: list[list[int]],
        player_id: int,
        deadline: float,
        stop_at: int,
    ) -> int:
        frontier = self._frontier_moves(grid)
        if frontier:
            candidates = frontier
        else:
            size = len(grid)
            candidates = [(r, c) for r in range(size) for c in range(size) if grid[r][c] == 0]

        wins = 0
        for row, col in candidates:
            if perf_counter() >= deadline:
                break
            if grid[row][col] != 0:
                continue
            grid[row][col] = player_id
            if self._has_connection(grid, player_id):
                wins += 1
            grid[row][col] = 0
            if wins >= stop_at:
                return wins

        return wins

    def _connection_distance(self, grid: list[list[int]], player_id: int) -> float:
        key = (self._grid_key(grid), player_id)
        cached = self._distance_cache.get(key)
        if cached is not None:
            return cached

        size = len(grid)
        opponent = 2 if player_id == 1 else 1
        dist = [[inf for _ in range(size)] for _ in range(size)]
        pq: list[tuple[float, int, int]] = []

        if player_id == 1:
            for row in range(size):
                cell = grid[row][0]
                if cell == opponent:
                    continue
                start = 0.0 if cell == player_id else 1.0
                dist[row][0] = start
                heappush(pq, (start, row, 0))
            target = lambda r, c: c == size - 1
        else:
            for col in range(size):
                cell = grid[0][col]
                if cell == opponent:
                    continue
                start = 0.0 if cell == player_id else 1.0
                dist[0][col] = start
                heappush(pq, (start, 0, col))
            target = lambda r, c: r == size - 1

        best = inf
        while pq:
            cost, row, col = heappop(pq)
            if cost != dist[row][col]:
                continue
            if target(row, col):
                best = cost
                break

            for nr, nc in self._neighbors(row, col, size):
                cell = grid[nr][nc]
                if cell == opponent:
                    continue
                step = 0.0 if cell == player_id else 1.0
                new_cost = cost + step
                if new_cost < dist[nr][nc]:
                    dist[nr][nc] = new_cost
                    heappush(pq, (new_cost, nr, nc))

        self._distance_cache[key] = best
        return best

    def _critical_path_cells(
        self,
        grid: list[list[int]],
        player_id: int,
        limit: int,
    ) -> list[tuple[int, int]]:
        size = len(grid)
        opponent = 2 if player_id == 1 else 1
        dist = [[inf for _ in range(size)] for _ in range(size)]
        parent: dict[tuple[int, int], tuple[int, int] | None] = {}
        pq: list[tuple[float, int, int]] = []

        if player_id == 1:
            for row in range(size):
                cell = grid[row][0]
                if cell == opponent:
                    continue
                start = 0.0 if cell == player_id else 1.0
                dist[row][0] = start
                parent[(row, 0)] = None
                heappush(pq, (start, row, 0))
            target = lambda r, c: c == size - 1
        else:
            for col in range(size):
                cell = grid[0][col]
                if cell == opponent:
                    continue
                start = 0.0 if cell == player_id else 1.0
                dist[0][col] = start
                parent[(0, col)] = None
                heappush(pq, (start, 0, col))
            target = lambda r, c: r == size - 1

        target_cell: tuple[int, int] | None = None
        while pq:
            cost, row, col = heappop(pq)
            if cost != dist[row][col]:
                continue
            if target(row, col):
                target_cell = (row, col)
                break

            for nr, nc in self._neighbors(row, col, size):
                cell = grid[nr][nc]
                if cell == opponent:
                    continue
                step = 0.0 if cell == player_id else 1.0
                new_cost = cost + step
                if new_cost < dist[nr][nc]:
                    dist[nr][nc] = new_cost
                    parent[(nr, nc)] = (row, col)
                    heappush(pq, (new_cost, nr, nc))

        if target_cell is None:
            return []

        path_cells: list[tuple[int, int]] = []
        cursor = target_cell
        while cursor is not None:
            r, c = cursor
            if grid[r][c] == 0:
                path_cells.append((r, c))
            cursor = parent.get(cursor)

        path_cells.reverse()
        return path_cells[:limit]

    def _best_span(self, grid: list[list[int]], player_id: int) -> int:
        size = len(grid)
        seen: set[tuple[int, int]] = set()
        best = 0

        for row in range(size):
            for col in range(size):
                if grid[row][col] != player_id or (row, col) in seen:
                    continue

                stack = [(row, col)]
                seen.add((row, col))
                min_axis = col if player_id == 1 else row
                max_axis = min_axis

                while stack:
                    r, c = stack.pop()
                    axis = c if player_id == 1 else r
                    if axis < min_axis:
                        min_axis = axis
                    if axis > max_axis:
                        max_axis = axis

                    for nr, nc in self._neighbors(r, c, size):
                        if grid[nr][nc] == player_id and (nr, nc) not in seen:
                            seen.add((nr, nc))
                            stack.append((nr, nc))

                span = max_axis - min_axis
                if span > best:
                    best = span

        return best

    def _group_strength(self, grid: list[list[int]], player_id: int) -> int:
        size = len(grid)
        total = 0
        for row in range(size):
            for col in range(size):
                if grid[row][col] != player_id:
                    continue
                for nr, nc in self._neighbors(row, col, size):
                    if grid[nr][nc] == player_id:
                        total += 1
        return total // 2

    def _frontier_moves(self, grid: list[list[int]]) -> list[tuple[int, int]]:
        size = len(grid)
        frontier: set[tuple[int, int]] = set()
        has_piece = False

        for row in range(size):
            for col in range(size):
                if grid[row][col] == 0:
                    continue
                has_piece = True
                for nr, nc in self._neighbors(row, col, size):
                    if grid[nr][nc] == 0:
                        frontier.add((nr, nc))

        if not has_piece:
            center = (size - 1) / 2.0
            ordered = sorted(
                ((r, c) for r in range(size) for c in range(size)),
                key=lambda move: abs(move[0] - center) + abs(move[1] - center),
            )
            return ordered[: min(size * 2, len(ordered))]

        return list(frontier)

    def _local_delta(self, grid: list[list[int]], row: int, col: int, player_id: int) -> int:
        opponent = 2 if player_id == 1 else 1
        own = 0
        opp = 0
        for nr, nc in self._neighbors(row, col, len(grid)):
            if grid[nr][nc] == player_id:
                own += 1
            elif grid[nr][nc] == opponent:
                opp += 1
        return own - opp

    def _axis_progress(self, row: int, col: int, size: int, player_id: int) -> float:
        if size <= 1:
            return 0.0
        center = (size - 1) / 2.0
        scale = center if center > 0 else 1.0
        axis = col if player_id == 1 else row
        return 1.0 - abs(center - axis) / scale

    def _neighbors(self, row: int, col: int, size: int) -> Iterable[tuple[int, int]]:
        if row % 2 == 0:
            deltas = [(-1, -1), (-1, 0), (0, -1), (0, 1), (1, -1), (1, 0)]
        else:
            deltas = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, 0), (1, 1)]

        for dr, dc in deltas:
            nr, nc = row + dr, col + dc
            if 0 <= nr < size and 0 <= nc < size:
                yield nr, nc

    def _has_connection(self, grid: list[list[int]], player_id: int) -> bool:
        size = len(grid)
        seen: set[tuple[int, int]] = set()
        stack: list[tuple[int, int]] = []

        if player_id == 1:
            for row in range(size):
                if grid[row][0] == player_id:
                    stack.append((row, 0))
                    seen.add((row, 0))

            while stack:
                row, col = stack.pop()
                if col == size - 1:
                    return True
                for nr, nc in self._neighbors(row, col, size):
                    if grid[nr][nc] == player_id and (nr, nc) not in seen:
                        seen.add((nr, nc))
                        stack.append((nr, nc))
        else:
            for col in range(size):
                if grid[0][col] == player_id:
                    stack.append((0, col))
                    seen.add((0, col))

            while stack:
                row, col = stack.pop()
                if row == size - 1:
                    return True
                for nr, nc in self._neighbors(row, col, size):
                    if grid[nr][nc] == player_id and (nr, nc) not in seen:
                        seen.add((nr, nc))
                        stack.append((nr, nc))

        return False

    def _extract_grid(self, board: HexBoard) -> list[list[int]]:
        if hasattr(board, "board"):
            source = board.board
        else:
            source = board
        return [list(row) for row in source]

    def _grid_key(self, grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(row) for row in grid)

    def _check_timeout(self, deadline: float) -> None:
        if perf_counter() >= deadline:
            raise TimeoutError

    def _time_budget_for(self, size: int, empties: int) -> float:
        if empties <= 1:
            return 0.02

        occupancy = 1.0 - (empties / (size * size))
        base = 1.0 + min(2.4, size / 8.0)
        phase_bonus = 0.85 if 0.2 <= occupancy <= 0.85 else 0.35
        return min(self.max_time_budget, base + phase_bonus)

    def _max_depth_for(self, size: int, empties: int) -> int:
        if empties > 170:
            return 2
        if empties > 100:
            return 3
        if empties > 45:
            return 4
        if size <= 7:
            return 6
        if empties < 16:
            return 6
        return 5

    def _search_width(self, size: int, empties: int, depth: int) -> int:
        if empties <= 1:
            return 1

        if depth == 0:
            base = max(12, int(size * 1.5))
        elif depth == 1:
            base = max(10, int(size * 1.2))
        elif depth == 2:
            base = max(8, int(size * 0.9))
        else:
            base = max(6, int(size * 0.7))

        return min(empties, base)

    def _fallback_move(self, candidates: list[tuple[int, int]], size: int) -> tuple[int, int]:
        center = (size - 1) / 2.0
        return min(candidates, key=lambda move: abs(move[0] - center) + abs(move[1] - center))
