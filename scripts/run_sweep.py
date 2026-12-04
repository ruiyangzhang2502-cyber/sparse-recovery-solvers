import sys
import os
import os.path as path

ROOT = path.dirname(path.dirname(path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import yaml

from src.utils import load_config
from src.data import generate_dataset


def run_sweep():
    config = load_config(
        path.join(ROOT, "configs", "base.yaml"),
        path.join(ROOT, "configs", "sweep.yaml")
    )

    sparsity_list = config["sweep"]["sparsity"]
    snr_db_list = config["sweep"]["snr_db"]

    for sparsity in sparsity_list:
        for snr_db in snr_db_list:
            config["signal"]["sparsity"] = sparsity
            config["signal"]["snr_db"] = snr_db

            X_true, Y, D, sigmas = generate_dataset(config)

            folder_name = f"s{sparsity}_snr{snr_db}"
            out_dir = path.join(ROOT, "data", folder_name)
            os.makedirs(out_dir, exist_ok=True)

            metadata = {
                "experiment": config["experiment"],
                "dictionary": config["dictionary"],
                "signal": config["signal"]
            }

            np.savez(path.join(out_dir, "dataset.npz"), X_true=X_true, Y=Y, D=D, sigmas=sigmas)
            with open(path.join(out_dir, "metadata.yaml"), "w", encoding="utf-8") as f:
                yaml.dump(metadata, f, allow_unicode=True)
            print(f"生成: {folder_name}, X_true shape={X_true.shape}")


if __name__ == "__main__":
    run_sweep()