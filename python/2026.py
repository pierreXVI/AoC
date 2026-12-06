import collections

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


    part1 = sum(map(factor_barcode, barcodes))
    part2 = factor_barcode(''.join(barcodes))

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
        ring = set(d for s in rings[-1] for d in graph[s] if not d in visited)
        if not ring:
            break
        rings.append(ring)

    coords = {1: (47, 30), 2: (29, 59), 3: (56, 35)}


    part1 = next(iter(rings[-1]))
    part2 = 0

    print("Part 1: ", part1)
    print("Part 2: ", part2)


if __name__ == '__main__':
    utils.time_me(day6)()
