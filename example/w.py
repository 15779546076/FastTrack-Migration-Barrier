import os
import sys
from multiprocessing import freeze_support

# Always import FastTrack from this workspace checkout.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from FastTrack import perc_barrier


def main():
    perc_barrier("LiFePO4.cif", "Li", 1, pes_visualization=True)


if __name__ == "__main__":
    freeze_support()
    main()
