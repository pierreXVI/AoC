import collections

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


def day3():
    with open(utils.get_input(YEAR, 3)) as inp:
        grid = list(map(str.rstrip, inp.readlines()))

    def is_tree(x, y):
        return 0 <= x < len(grid) and 0 <= y < len(grid[0]) and grid[x][y] == '#'

    part1 = part2 = 0
    for i in range(len(grid) - 1):
        for j in range(len(grid[0]) - 1):
            if not is_tree(i, j):
                continue
            for di in range(1, len(grid) - i):
                for dj in range(len(grid[0]) - j):
                    if is_tree(i + di, j + dj) and is_tree(i - dj, j + di) and is_tree(i + di - dj, j + di + dj):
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
            return (4, None, None)
        elif s == "bksp":
            return (5, None, None)
        elif s[0] == "*":
            return (1, int(s[1:]), None)
        elif s[0] == "/":
            return (2, int(s[1:]), None)
        elif "->" in s:
            s = s.split("->")
            return (3, s[0], s[1])
        return (0, int(s), None)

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
    for _ in range(3):
        new_numbers = {apply_op(n, o) for n in numbers for o in ops}
        new_numbers = {n for n in new_numbers if n < 10000 and n not in numbers}
        numbers |= new_numbers
    part1 = sum(numbers)

    while new_numbers:
        new_numbers = {apply_op(n, o) for n in numbers for o in ops}
        new_numbers = {n for n in new_numbers if n < 10000 and n not in numbers}
        numbers |= new_numbers
    part2 = sum(numbers)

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

    rings = [{k for k in graph if len(graph[k]) == 2}]
    visited = set()
    while True:
        visited |= rings[-1]
        ring = set(d for s in rings[-1] for d in graph[s] if d not in visited)
        if not ring:
            break
        rings.append(ring)
    part1 = next(iter(rings[-1]))

    top_left = next(iter(rings[0]))
    coords = {top_left: np.array([0, 0])}
    visited = {top_left}
    dx = 1

    n = next(iter(graph[top_left]))
    coords[n] = np.array([1, 0])
    visited.add(n)

    def neighbors_on_border(x):
        return {v for v in graph[x] if v not in visited and len(graph[v] - visited) < 3}

    while True:
        neighbors = neighbors_on_border(n)
        if len(neighbors) == 2:
            # It seems the line before us is the last line.
            # We should probably handle this but I don't want to.
            break
        neighbor = next(iter(neighbors))
        coords[neighbor] = np.array([coords[n][0] + dx, coords[n][1]])
        visited.add(neighbor)
        if len(graph[neighbor] - visited) == 0:
            break
        elif len(graph[neighbor] - visited) == 1:
            neighbor_below = next(iter(graph[neighbor] - visited))
            coords[neighbor_below] = coords[neighbor][0], coords[neighbor][1] + 1
            visited.add(neighbor_below)
            dx = -dx
            neighbors = neighbors_on_border(neighbor_below)
            assert len(neighbors) == 2
            assert len(neighbors & graph[n]) == 1
            n = next(iter(neighbors & graph[n]))
            coords[n] = coords[neighbor_below][0] + dx, coords[neighbor_below][1]
            visited.add(n)
        else:
            n = neighbor

    actual_coords = {1: np.array([47, 30]), 2: np.array([29, 59]), 3: np.array([56, 35])}
    if abs(coords[2][0] - coords[1][0]) != abs(actual_coords[2][0] - actual_coords[1][0]):
        transform = np.matrix([[0, 1], [1, 0]])
    else:
        transform = np.eye(2)
    if ((transform @ (coords[2] - coords[1]))[0, 1] != (actual_coords[2] - actual_coords[1])[1]):
        transform[1, 0] *= -1

    b = actual_coords[1] - transform.dot(coords[1])[0]
    coord = transform.dot(coords[2026]) + b
    part2 = f"{coord[0, 0]},{coord[0, 1]}"

    print("Part 1: ", part1)
    print("Part 2: ", part2)


def day7():
    instructions = []
    coords = {}
    with open(utils.get_input(YEAR, 7)) as inp:
        for line in inp.readlines():
            k, ins = line.rstrip().split(" ", maxsplit=1)
            if ins.startswith("is at"):
                coords[k] = np.fromiter(map(int, ins[6:].split(",")), dtype=int)
            elif ins.startswith("is between"):
                preqs = ins[11:].split(" and ")
                instructions.append([k, sorted(preqs), "b", None])
            else:
                ins = ins[3:].split(" from ")
                delta = np.fromiter(map(int, ins[0].split(",")), dtype=int)
                instructions.append([k, [ins[1]], "d", delta])

    while True:
        removed = False

        for k, preqs, kind, delta in instructions:
            if all(p in coords for p in preqs):
                if kind == "a":
                    coords[k] = 2 * coords[preqs[0]] - coords[preqs[1]]
                elif kind == "b":
                    coords[k] = (coords[preqs[0]] + coords[preqs[1]]) // 2
                else:
                    coords[k] = coords[preqs[0]] + delta
                removed = True

        if not removed:
            break
        instructions = [ins for ins in instructions if ins[0] not in coords]

    part1 = coords["SHOVEL"]
    # part2 = coords["X"]

    print("Part 1: ", f'{part1[0]},{part1[1]}')
    # print("Part 2: ", f'{part2[0]},{part2[1]}')


if __name__ == '__main__':
    utils.time_me(day7)()
