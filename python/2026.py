import bisect
import collections
import heapq

import numpy as np

import utils

YEAR = 2026


def day1():
    with open(utils.get_input(YEAR, 1)) as inp:
        ids = collections.defaultdict(int)
        for i in map(int, inp):
            ids[i] += 1
    ids = sorted(ids, key=ids.get)
    print("Part 1:", ids[-1] * ids[-2] * ids[-3])
    print("Part 2:", ids[0] * ids[1] * ids[2])


def day2():
    with open(utils.get_input(YEAR, 2)) as inp:
        instructions = inp.readline().rstrip()

    part1 = 0
    mapping = {c: i for i, c in enumerate("roygbv")}
    for c in instructions:
        part1 += (mapping[c] - part1 % 6) % 6 or 6

    part2 = 0
    delta = 0
    for c in "rvbgyo":
        count = instructions.count(c)
        part2, delta = (part2, delta + 1) if count == 0 else (part2 + 6 * count - delta, 1)

    print("Part 1: ", part1)
    print("Part 2: ", part2)

def day2_sneaky():
    mapping = {c: i for i, c in enumerate("roygbv")}
    with open(utils.get_input(YEAR, 2)) as inp:
        instructions = list(map(mapping.get, inp.readline().rstrip()))

    print("Part 1: ", 6 * sum(instructions[i] <= instructions[i - 1] for i in range(1, len(instructions))) + instructions[-1])
    print("Part 2: ", 6 * len(instructions) - next(i for i in range(6, 0, -1) if i in instructions))


def day3():
    with open(utils.get_input(YEAR, 3)) as inp:
        grid = np.array([list(line[:-1]) for line in inp])

    trees = np.transpose(np.where(grid == "#"))

    def is_tree(x, y):
        return 0 <= x < len(grid) and 0 <= y < len(grid[0]) and grid[x][y] == '#'

    part1 = part2 = 0
    for i_tree, (i, j) in enumerate(trees):
        for ii, jj in trees[i_tree + 1:]:
            di, dj = ii - i, jj - j
            if ii > i and jj >= j and is_tree(i - dj, j + di) and is_tree(ii - dj, jj + di):
                if dj == 0:
                    part1 += 1
                part2 += 1

    print("Part 1: ", part1)
    print("Part 2: ", part2)


def day4():
    with open(utils.get_input(YEAR, 4)) as inp:
        barcodes = list(map(str.rstrip, inp.readlines()))

    def is_valid(barcode, n):
        buffer = ['?'] * n
        for i, c in enumerate(barcode):
            if c == '?':
                continue
            j = i % n
            if buffer[j] == '?':
                buffer[j] = c
            if buffer[j] != c:
                return False
        return True

    def factor_barcode(barcode):
        for n in range(1, len(barcode)):
            if is_valid(barcode, n):
                return n
        return len(barcode)

    print("Part 1: ", sum(map(factor_barcode, barcodes)))
    print("Part 2: ", factor_barcode(''.join(barcodes)))


def day5():
    def parse_button(s):
        s = s.strip()[1:-1]
        if s == "oct":
            return (4,)
        elif s == "bksp":
            return (5,)
        elif s[0] == "*":
            return (1, int(s[1:]),)
        elif s[0] == "/":
            return (2, int(s[1:]),)
        elif "->" in s:
            s = s.split("->")
            return (3, s[0], s[1])
        return (0, int(s),)

    with open(utils.get_input(YEAR, 5)) as inp:
        ops = list(map(parse_button, inp.readline().split(" ")))

    def apply_op(n, op):
        if op[0] == 0:
            return 10 * n + op[1]
        elif op[0] == 1:
            return op[1] * n
        elif op[0] == 2:
            return n // op[1]
        elif op[0] == 3:
            return int(str(n).replace(op[1], op[2]))
        elif op[0] == 4:
            return int(oct(n)[2:])
        else:
            return n // 10

    numbers = {0}
    all_numbers = numbers
    for _ in range(3):
        numbers = {nn for n in numbers for o in ops if (nn := apply_op(n, o)) < 10000 and not nn in all_numbers}
        all_numbers |= numbers
    part1 = sum(all_numbers)

    while numbers:
        numbers = {nn for n in numbers for o in ops if (nn := apply_op(n, o)) < 10000 and not nn in all_numbers}
        all_numbers |= numbers
    part2 = sum(all_numbers)

    print("Part 1: ", part1)
    print("Part 2: ", part2)


def day6():
    graph = collections.defaultdict(set)
    with open(utils.get_input(YEAR, 6)) as inp:
        for source, destinations in map(lambda s: s.rstrip().split("-"), inp):
            source = int(source)
            destinations = set(map(int, destinations.split(",")))
            for d in destinations:
                graph[d].add(source)
            graph[source].update(destinations)

    corners = {k for k in graph if len(graph[k]) == 2}

    bottom_left = next(iter(corners))
    coords = {bottom_left: np.array([0, 0])}
    grid = [[bottom_left]]
    n = bottom_left
    while True:
        nn = next(iter(v for v in graph[n] if v not in coords and len(graph[v]) < 4))
        coords[nn] = coords[n] + (1, 0)
        n = nn
        grid[-1].append(n)
        if n in corners:
            break
    while True:
        grid.append([])
        for n in grid[-2]:
            nn = next(v for v in graph[n] if v not in coords)
            coords[nn] = coords[n] + (0, 1)
            n = nn
            grid[-1].append(n)
        if len(coords) == len(graph):
            break

    coords_true = {1: np.array([47, 30]), 2: np.array([29, 59]), 3: np.array([56, 35])}
    v12_true = coords_true[2] - coords_true[1]
    v12 = coords[2] - coords[1]

    transform = np.eye(2, dtype=int)
    if abs(v12[0]) != abs(v12_true[0]):
        transform = np.array([[0, 1], [1, 0]], dtype=int)
        v12 = transform.dot(coords[2] - coords[1])
    if v12[0] != v12_true[0]:
        transform = np.array([[-1, 0], [0, 1]], dtype=int) @ transform
        v12 = transform @ (coords[2] - coords[1])
    if v12[1] != v12_true[1]:
        transform = np.array([[1, 0], [0, -1]], dtype=int) @ transform
        v12 = transform @ (coords[2] - coords[1])
    coord = transform @ (coords[2026] - coords[1]) + coords_true[1]
    part2 = f"{coord[0]},{coord[1]}"

    print("Part 1: ", grid[len(grid) // 2][len(grid[0]) // 2])
    print("Part 2: ", part2)


def day7():
    equations = []
    symbols = set()
    with open(utils.get_input(YEAR, 7)) as inp:
        for line in inp.readlines():
            k, ins = line.rstrip().split(" ", maxsplit=1)
            if ins.startswith("is at"):
                equations.append([k, [], "c", np.fromiter(map(int, ins[6:].split(",")), dtype=int)])
            elif ins.startswith("is between"):
                preqs = ins[11:].split(" and ")
                equations.append([k, preqs, "b", None])
            else:
                ins = ins[3:].split(" from ")
                delta = np.fromiter(map(int, ins[0].split(",")), dtype=int)
                equations.append([k, [ins[1]], "d", delta])
            symbols |= {equations[-1][0], *equations[-1][1]}
    mapping = {s: i for i, s in enumerate(symbols)}

    # What is rounding error anyway?
    m = np.zeros((len(equations), len(mapping) + 2))
    for i_equation, (k, preqs, kind, delta) in enumerate(equations):
        if kind == "b":
            m[i_equation, mapping[k]] = 2
            m[i_equation, mapping[preqs[0]]] = -1
            m[i_equation, mapping[preqs[1]]] = -1
            m[i_equation, -2:] = 0
        elif kind == "c":
            m[i_equation, mapping[k]] = 1
            m[i_equation, -2:] = delta
        else:
            m[i_equation, mapping[k]] = 1
            m[i_equation, mapping[preqs[0]]] = -1
            m[i_equation, -2:] = delta

    p = np.arange(m.shape[0])
    pivots = {}
    r = 0
    for j in range(m.shape[1]):
        if r >= m.shape[0]:
            break
        k = np.argmax(np.abs(m[r:, j])) + r
        if m[k, j] != 0:
            m[k] /= m[k, j]
            if k != r:
                m[[k, r]] = m[[r, k]]
                p[[k, r]] = p[[r, k]]
            for i in range(m.shape[0]):
                if i != r:
                    m[i] -= m[i, j] * m[r]
            r += 1
            pivots[j] = len(pivots)

    part1 = m[pivots[mapping["SHOVEL"]], -2:].astype(int)
    part2 = m[pivots[mapping["X"]], -2:].astype(int)

    print("Part 1: ", f'{part1[0]},{part1[1]}')
    print("Part 2: ", f'{part2[0]},{part2[1]}')


def day8():
    with open(utils.get_input(YEAR, 8)) as inp:
        seed = inp.readline().rstrip().split()[1]
        pw_start = int(inp.readline().rstrip().split()[2])
        pw_length = int(inp.readline().rstrip().split()[2])

    def password(start):
        pw = ""
        for i in range(start, start + pw_length):
            while not i <= len(seed):
                j = int(np.ceil((np.sqrt(1 + 8 * (i - len(seed))) - 1) / 2))
                i = j + len(seed) + j * (j + 1) // 2 - i
            pw += seed[i - 1]
        return pw

    print("Part 1: ", password(pw_start))
    print("Part 2: ", password(pw_start + 100000000000000))


def day9():
    with open(utils.get_input(YEAR, 9)) as inp:
        input_grid = np.array([list(line[:-1]) for line in inp])

    possible_map = {
        "|": {"u": {"|", "F", "7"}, "d": {"|", "L", "J"}, "l": {"|", "7", "J"}, "r": {"|", "F", "L"}},
        "-": {"u": {"-", "L", "J"}, "d": {"-", "F", "7"}, "l": {"-", "F", "L"}, "r": {"-", "7", "J"}},
        "F": {"u": {"-", "L", "J"}, "d": {"|", "L", "J"}, "l": {"|", "7", "J"}, "r": {"-", "7", "J"}},
        "7": {"u": {"-", "L", "J"}, "d": {"|", "L", "J"}, "l": {"-", "F", "L"}, "r": {"|", "F", "L"}},
        "L": {"u": {"|", "F", "7"}, "d": {"-", "F", "7"}, "l": {"|", "7", "J"}, "r": {"-", "7", "J"}},
        "J": {"u": {"|", "F", "7"}, "d": {"-", "F", "7"}, "l": {"-", "F", "L"}, "r": {"|", "F", "L"}},
        "#": {"u": {"-", "L", "J"}, "d": {"-", "F", "7"}, "l": {"|", "7", "J"}, "r": {"|", "F", "L"}}
    }
    shift_map = {"u": (-1, 0), "d": (1, 0), "l": (0, -1), "r": (0, 1)}
    score_map = {"|": 2, "-": 3, "F": 5, "7": 7, "L": 11, "J": 13}
    direction_map = {
        "|": {"u": "u", "d": "d"},
        "-": {"l": "l", "r": "r"},
        "F": {"u": "r", "l": "d"},
        "7": {"r": "d", "u": "l"},
        "L": {"d": "r", "l": "u"},
        "J": {"d": "l", "r": "u"}
    }


    n_free = input_grid.size - np.sum(input_grid == "#")

    class GridSolver:
        def __init__(self, grid, alts=None):
            self.grid = grid.copy()
            self.ni, self.nj = self.grid.shape

            self.updated = []

            if alts is not None:
                self.alts = {k: v.copy() for k, v in alts.items()}
            else:
                self.alts = {(i, j): {"|", "-", "F", "7", "L", "J"} for i in range(self.ni) for j in range(self.nj)}

                for i in range(self.ni):
                    self.alts[i,           0] &= possible_map["|"]["r"]
                    self.alts[i, self.nj - 1] &= possible_map["|"]["l"]
                    self.updated += [(i, 0), (i, self.nj - 1)]
                for j in range(self.ni):
                    self.alts[          0, j] &= possible_map["-"]["d"]
                    self.alts[self.ni - 1, j] &= possible_map["-"]["u"]
                    self.updated += [(0, j), (self.ni - 1, j)]
                for i in range(self.ni):
                    for j in range(self.nj):
                        if self.grid[i, j] != ".":
                            self.resolve_tile(i, j, self.grid[i, j])

        def resolve_tile(self, i, j, c):
            self.grid[i, j] = c
            del self.alts[i, j]
            for direction, shift in shift_map.items():
                ii, jj = i + shift[0], j + shift[1]
                if not 0 <= ii < self.ni or not 0 <= jj < self.nj or not self.grid[ii, jj] == ".":
                    continue
                self.alts[ii, jj] &= possible_map[self.grid[i, j]][direction]
                self.updated.append((ii, jj))

        def reduce(self):
            while self.updated:
                previously_updated, self.updated = self.updated, []
                for i, j in previously_updated:
                    if self.grid[i, j] == "." and len(self.alts[i, j]) == 1:
                        self.resolve_tile(i, j, next(iter(self.alts[i, j])))

        def score(self):
            return sum((1 + i + 1000 * j) * score_map[self.grid[i, j]] for i in range(self.ni) for j in range(self.nj) if self.grid[i, j] in score_map)

        def get_next_avail(self):
            for i in range(self.ni):
                for j in range(self.nj):
                    if self.grid[i, j] == ".":
                        return i, j

        def advance(self, start, end, direction=None):
            i, j = start
            direction = direction if direction is not None else next(iter(direction_map[self.grid[i, j]].keys()))
            visited = 1
            while True:
                direction = direction_map[self.grid[i, j]][direction]
                shift = shift_map[direction]
                i, j = i + shift[0], j + shift[1]
                if (i, j) == end or self.grid[i, j] == ".":
                    break
                visited += 1
            return (i, j), visited, direction

        def has_loop(self, i0, j0):
            (i, j), visited, _ = self.advance((i0, j0), (i0, j0))
            return (i, j) == (i0, j0) and visited < n_free

        def remove_loops(self):
            for i in range(self.ni):
                for j in range(self.nj):
                    if self.grid[i, j] == ".":
                        for c in self.alts[i, j].copy():
                            new_g = GridSolver(self.grid, self.alts)
                            new_g.resolve_tile(i, j, c)
                            new_g.reduce()
                            if new_g.has_loop(i, j):
                                self.alts[i, j].remove(c)
                                self.updated.append((i, j))

        def __str__(self):
            return "\n".join([''.join(g) for g in self.grid])

    grid_solver = GridSolver(input_grid)
    grid_solver.reduce()
    print("Part 1: ", grid_solver.score())

    while True:
        grid_solver.remove_loops()
        stop = len(grid_solver.updated) == 0
        grid_solver.reduce()
        if stop:
            break

    to_check = [grid_solver]
    while to_check:
        g = to_check.pop()
        avail = g.get_next_avail()
        if avail is None:
            break
        i0, j0 = avail
        for c in g.alts[i0, j0]:
            new_g = GridSolver(g.grid, g.alts)
            new_g.resolve_tile(i0, j0, c)
            new_g.reduce()
            if not new_g.has_loop(i0, j0):
                to_check.append(new_g)


    print("Part 2: ", g.score())


def day10():
    with open(utils.get_input(YEAR, 10)) as inp:
        grids = []
        lines = []
        for line in map(str.rstrip, inp):
            if not line:
                grids.append(np.array([list(line) for line in lines]))
                lines.clear()
            else:
                lines.append(line)
        if lines:
            grids.append(np.array([list(line) for line in lines]))

    steps = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=int)

    part1 = part2 = 1
    for grid in grids:
        starts = np.transpose(np.where(grid == "@"))
        ends = np.transpose(np.where(grid == "S"))

        costs = np.full(grid.shape, -1, dtype=int)
        queue = [(0, i, j) for i, j in ends]
        while queue:
            c, i, j = heapq.heappop(queue)
            costs[i, j] = c
            for di, dj in steps:
                ii, jj = i + di, j + dj
                if not grid[ii, jj] == "#" and not 0 <= costs[ii, jj] <= c + 1:
                    heapq.heappush(queue, (c + 1, ii, jj))
        part1 *= np.sum(costs[*starts.T])

        starts_tuple = tuple(starts.flat)
        queue = [(np.max(costs[*starts.T]), 0, starts_tuple)]
        visited = {starts_tuple : 0}
        while queue:
            estimated_cost, n_steps, r = heapq.heappop(queue)
            if estimated_cost == n_steps:
                part2 *= n_steps
                break
            r = np.array(r).reshape((-1, 2))
            n_steps += 1
            for step in steps:
                rr = r + step
                mask = grid[*rr.T] == "#"
                rr[mask] = r[mask]
                rr_tuple = tuple(rr.flat)
                if rr_tuple not in visited or n_steps < visited[rr_tuple]:
                    visited[rr_tuple] = n_steps
                    heapq.heappush(queue, (np.max(costs[*rr.T]) + n_steps, n_steps, rr_tuple))

    print("Part 1: ", part1)
    print("Part 2: ", part2)


def day11():
    with open(utils.get_input(YEAR, 11)) as inp:
        instructions = []
        for line in inp:
            tokens = line[:-1].split()
            if tokens[2] == "acc":
                instructions.append([True, int(tokens[4]), None])
            else:
                instructions.append([False, int(tokens[2]), None])
            if len(tokens) > 5:
                instructions[-1][-1] = (tokens[7], int(tokens[8]))

    part1 = 2026
    for add, v, cond in instructions:
        if cond is None or cond[0] == "<" and part1 < cond[1] or cond[0] == ">" and part1 > cond[1]:
            part1 = v + part1 if add else v - part1

    ranges = [[2026, 2026]]
    for add, v, cond in instructions[::-1]:
        new_ranges = []
        for start, end in ranges:
            new_start, new_end = (start - v, end - v) if add else (v - end, v - start)
            if cond is None:
                new_ranges.append([new_start, new_end])
            elif cond[0] == "<":
                if not end < cond[1]:
                    new_ranges.append([max(start, cond[1]), end])
                if new_start < cond[1]:
                    new_ranges.append([new_start, min(new_end, cond[1] - 1)])
            else:
                if not start > cond[1]:
                    new_ranges.append([start, min(end, cond[1])])
                if new_end > cond[1]:
                    new_ranges.append([max(new_start, cond[1] + 1), new_end])

        new_ranges.sort()
        ranges = [new_ranges[0]]
        for start, end in new_ranges[1:]:
            if start <= ranges[-1][-1] + 1:
                ranges[-1][-1] = end
            else:
                ranges.append([start, end])


    print("Part 1: ", part1)
    print("Part 2: ", sum(end - start + 1 for start, end in ranges))



if __name__ == '__main__':
    utils.time_me(day11)()
