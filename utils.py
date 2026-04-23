import numpy as np
import os
from enum import Enum
import json

abs_path = os.path.dirname(os.path.abspath(__file__))


class SystemSize(Enum):
    SMALL = "small"
    LARGE = "large"


def read_binary_file(dir, fname) -> np.ndarray:
    pos_file = dir + fname + ".bin"
    meta_file = dir + fname + "_binary_metadata.json"

    with open(meta_file, "r") as f:
        metadata = json.load(f)

    n_rows = metadata["n_rows"]
    row_size = metadata["row_size"]
    dtype = np.dtype(metadata["dtype"])

    data = np.fromfile(pos_file, dtype=dtype)
    data = data.reshape((n_rows, row_size))
    return data


def write_row_binary(out_dir, fname, row, n_blobs, out_dtype="float32") -> None:
    pos_file = out_dir + fname + ".bin"
    meta_file = out_dir + fname + "_binary_metadata.json"

    row = np.array(row, dtype=out_dtype)
    if not os.path.exists(meta_file):
        metadata = {
            "row_size": row.size,
            "N": n_blobs,
            "n_rows": 1,  # account for row about to be written
            "dtype": out_dtype,
        }
        with open(meta_file, "w") as f:
            json.dump(metadata, f, indent=4)
    else:
        with open(meta_file, "r") as f:
            metadata = json.load(f)
            metadata["n_rows"] += 1
        with open(meta_file, "w") as f:
            json.dump(metadata, f, indent=4)

    with open(pos_file, "ab") as f:
        row.tofile(f)


def load_rigid_config(file_name):
    with open(file_name, "r") as f:
        _ = f.readline()
        params = f.readline().strip().split(",")
        sep = float(params[0].split(" ")[1])
        N = int(params[1])
        rg = float(params[2])
        rh = int(params[3])
        cfg = np.loadtxt(f, delimiter=" ")
        params = {"sep": sep, "N": N, "Rg": rg, "Rh": rh}
    return cfg, params


def get_save_dir(k_bend, system_size, run_no=None):

    file_path = abs_path + f"/out/implicit/{system_size}/{k_bend}/"
    if run_no is not None:
        test_path = file_path + f"run_{run_no}/"
        if not os.path.exists(test_path):
            raise ValueError(
                f"Specified run_no {run_no} does not exist at path {test_path}"
            )
        return test_path

    run_no = 0
    test_path = file_path + f"run_{run_no}/"
    while os.path.exists(test_path):
        run_no += 1
        test_path = file_path + f"run_{run_no}/"
    os.makedirs(test_path)

    return test_path
