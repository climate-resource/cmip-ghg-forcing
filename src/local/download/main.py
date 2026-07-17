"""
Download all datasets, driven by config_ch4.yaml / config_co2.yaml.
"""

import argparse
from pathlib import Path

from local.config import load_config
from local.download import download

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    pipeline_config = load_config(args.config)
    gas = pipeline_config["gas"]
    ground_datasets = pipeline_config["ground_datasets"]

    gb_download_path = Path("data/ground_based_data/")
    sat_download_path = Path("data/satellite_data/")

    if "NOAA_insitu" in ground_datasets:
        print("Downloading NOAA in-situ data")
        download.NOAA_ground_based_data(
            gb_download_path / "NOAA/",
            {"gas": gas, "folder": "in-situ", "sampling": "insitu"},
        )

    if "NOAA_flask" in ground_datasets:
        print("Downloading NOAA flask data")
        download.NOAA_ground_based_data(
            gb_download_path / "NOAA/",
            {"gas": gas, "folder": "flask", "sampling": "flask"},
        )

    if "AGAGE" in ground_datasets:
        print("Downloading AGAGE data")
        download.AGAGE_ground_based_data(gb_download_path / "AGAGE/", gas)

    print("Downloading satellite data")
    download.satellite_data(sat_download_path, gas)
