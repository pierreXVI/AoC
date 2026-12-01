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




if __name__ == '__main__':
    utils.time_me(day1)()
