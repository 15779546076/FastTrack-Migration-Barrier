import os

from FastTrack.NEPPredictor import NEPCalculator, predict_batch as nep_predict_batch


def Calculator():
    NEP_FILE = os.environ.get(
        "FASTTRACK_NEP_FILE",
        r"e:\FastTrack-main\nep89_20250409\nep89_20250409.txt",
    )
    os.environ.setdefault(
        "FASTTRACK_NEP_EXE",
        r"e:\FastTrack-main\nep_prediction\nep.exe",
    )
    VERBOSE = os.environ.get("FASTTRACK_VERBOSE", "1") not in {"0", "false", "False"}

    return NEPCalculator(nep_file=NEP_FILE, verbose=VERBOSE)


def predict_batch(calc, atoms_list, batch_size=128):
    return nep_predict_batch(calc, atoms_list, batch_size=batch_size)
