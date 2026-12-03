"""Author the MJCF and converted mesh assets without launching the simulation."""
import argparse

from mecharm_twin.model import build_scene, load_station


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station")
    args = parser.parse_args()
    print(build_scene(load_station(args.station)))
