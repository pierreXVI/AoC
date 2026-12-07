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
        new_numbers = {nn := apply_op(n, o) for n in numbers for o in ops}
        new_numbers = {n for n in new_numbers if n < 10000 and n not in numbers}
        numbers |= new_numbers
    part1 = sum(numbers)

    while new_numbers:
        new_numbers = {nn := apply_op(n, o) for n in numbers for o in ops}
        new_numbers = {n for n in new_numbers if n < 10000 and n not in numbers}
        numbers |= new_numbers
    part2 = sum(numbers)

    print("Part 1: ", part1)
    print("Part 2: ", part2)



if __name__ == '__main__':
    utils.time_me(day5)()
