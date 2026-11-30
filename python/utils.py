import os
import time

import numpy as np
import requests

import aoc_session_cookie


np.set_printoptions(linewidth=300)

ROOT = 'data'
URL = "https://adventofcode.com/{0}/day/{1}/input"

def _download_input(year, day, path):
    os.makedirs(os.path.join(ROOT, year), exist_ok=True)
    response = requests.get(URL.format(year, day), cookies={'session': aoc_session_cookie.SESSION_COOKIE})
    if not response:
        raise ConnectionError("Cannot get input from url \"{0}\"".format(response.url))
    with open(path, 'w') as f:
        f.write(response.content.decode())


def get_input(year, day):
    year, day = str(year), str(day)
    path = os.path.join(ROOT, year, day)
    if not os.path.exists(path):
        _download_input(year, day, path)
    return path


def time_me(f):
    def timed_f(*args, **kwargs):
        start_time = time.time()
        out = f(*args, **kwargs)
        print("\nRan in {0}s".format(time.time() - start_time))
        return out

    return timed_f
