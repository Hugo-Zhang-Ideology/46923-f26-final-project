"""Small CLI entry point; pipeline classes remain importable by module name."""

import argparse

from .pipeline import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    print(run(args.config))
