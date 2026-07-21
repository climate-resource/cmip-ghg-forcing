"""
Plot OBS4MIPs satellite data: zonal-mean trends and averaging-kernel diagnostics.
"""

import argparse
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from local.config import load_config
from local.processing.utils import SAT_DEFAULT, get_clean_sat_data, get_plots_dir


def save_gif(data, title_prefix: str, plots_dir: Path, save_file: str):
    """Render one frame per time step and stitch them into a GIF."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        frames = []
        for i in range(len(data["time"])):
            plt.figure(figsize=(10, 6))
            data[i, :, :].plot()
            plt.title(f"{title_prefix} - Month {i + 1}")

            frame_path = Path(tmp_dir) / f"frame_{i}.png"
            plt.savefig(frame_path, format="png", bbox_inches="tight", dpi=100)
            plt.close()
            frames.append(Image.open(frame_path))

        frames[0].save(
            plots_dir / save_file,
            save_all=True,
            append_images=frames[1:],
            duration=500,
            loop=0,
            optimize=True,
        )
    print(f"Plot saved as {plots_dir}/{save_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--zonal", action="store_true")
    parser.add_argument("--surface-gif", action="store_true")
    parser.add_argument("--kernel-gif", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    gas = config["gas"]
    sat_gas = f"x{gas}"

    plots_dir = get_plots_dir(gas, "raw")
    sat_data = get_clean_sat_data(gas)

    if args.zonal:
        stderr_var = f"{sat_gas}_stderr"
        sat_data[stderr_var] = sat_data[stderr_var].where(
            sat_data[stderr_var] != SAT_DEFAULT, np.nan
        )

        sat_data[sat_gas].mean("lon").plot()
        plt.title(f"{sat_gas} zonal averaged")
        save_file = f"OBS4MIPs_zonal_{gas}"
        plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
        plt.close()
        print(f"Plot saved as {plots_dir}/{save_file}")

        sat_data[stderr_var].mean("lon").plot()
        plt.title(f"{sat_gas} stderr zonal averaged")
        save_file = f"OBS4MIPs_stderr_{gas}"
        plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
        plt.close()
        print(f"Plot saved as {plots_dir}/{save_file}")

    if args.surface_gif or args.kernel_gif:
        var = f"vmr_profile_{gas}_apriori"
        sat_data[var] = sat_data[var].where(sat_data[var] != SAT_DEFAULT, np.nan)

    if args.surface_gif:
        save_gif(
            sat_data[var][:, -1, :, :],
            f"{sat_gas} surface VMR",
            plots_dir,
            f"OBS4MIPs_surface_vmr_{gas}.gif",
        )

    if args.kernel_gif:
        save_gif(
            sat_data[var].mean("lon"),
            f"{sat_gas} VMR",
            plots_dir,
            f"OBS4MIPs_vmr_kernel_{gas}.gif",
        )
