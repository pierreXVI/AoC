#!/usr/bin/env python

import pathlib
import subprocess


def _run(*args):
    ierr = subprocess.run(args).returncode
    if ierr:
        exit(ierr)


def build(year, day):
    bdir = pathlib.Path("build")
    bdir.mkdir(exist_ok=True)
    _run("as", "-g", "-o", bdir / f"{year}_{day}.o", f"{year}/{day}.s")
    _run("as", "-g", "-o", bdir / "stdlib.o", "stdlib.s")
    _run("ld", "-o", bdir / f"{year}_{day}", bdir / f"{year}_{day}.o", bdir / "stdlib.o")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AoC assembly builder")
    parser.add_argument("year", type=int)
    parser.add_argument("day", type=int)
    args = parser.parse_args()
    build(args.year, args.day)
