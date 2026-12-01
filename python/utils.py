import os
import pathlib
import time

import requests

import aoc_session_cookie

try:
    import numpy as np
    np.set_printoptions(linewidth=300)
except ImportError:
    pass


ROOT = pathlib.Path(__file__).parent.parent / "data"
# ROOT = pathlib.Path(subprocess.run(['git', 'rev-parse', '--show-toplevel'], capture_output=True, text=True).stdout.rstrip()) / "data"

URL = "https://adventofcode.com/{0}/day/{1}/input"

def _download_input(year, day, path):
    os.makedirs(ROOT / year, exist_ok=True)
    response = requests.get(URL.format(year, day), cookies={'session': aoc_session_cookie.SESSION_COOKIE})
    if not response:
        raise ConnectionError("Cannot get input from url \"{0}\"".format(response.url))
    with open(path, 'w') as f:
        f.write(response.content.decode())


def get_input(year, day):
    year, day = str(year), str(day)
    path = ROOT / year / day
    if not path.exists():
        _download_input(year, day, path)
    return path


def time_me(f):
    def timed_f(*args, **kwargs):
        start_time = time.time()
        out = f(*args, **kwargs)
        print("\nRan in {0}s".format(time.time() - start_time))
        return out

    return timed_f


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AoC input downloader")
    parser.add_argument("year", type=int)
    parser.add_argument("day", type=int)
    args = parser.parse_args()
    get_input(args.year, args.day)
