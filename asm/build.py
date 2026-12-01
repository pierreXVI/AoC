#!/usr/bin/env python3

import pathlib
import subprocess

BUILD_DIR = pathlib.Path("build")

def _run(*args):
    ierr = subprocess.run(args).returncode
    if ierr:
        exit(ierr)


def build(year, day):
    BUILD_DIR.mkdir(exist_ok=True)
    _run("as", "-g", "-o", BUILD_DIR / f"{year}_{day}.o", f"{year}/{day}.s")
    _run("as", "-g", "-o", BUILD_DIR / "stdlib.o", "stdlib.s")
    _run("ld", "-o", BUILD_DIR / f"{year}_{day}", BUILD_DIR / f"{year}_{day}.o", BUILD_DIR / "stdlib.o")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AoC assembly builder")
    parser.add_argument("year", type=int)
    parser.add_argument("day", type=int)
    parser.add_argument("--run", nargs="*")
    args = parser.parse_args()
    build(args.year, args.day)
    if args.run is not None:
        _run(BUILD_DIR / f"{args.year}_{args.day}", *args.run)
