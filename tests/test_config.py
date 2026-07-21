"""
Tests for load_config in config.py.
"""

from local.config import load_config


def test_load_config_reads_yaml_fields(tmp_path):
    path = tmp_path / "config_test.yaml"
    path.write_text(
        "gas: ch4\n"
        "ground_datasets:\n"
        "  - AGAGE\n"
        "  - NOAA_insitu\n"
        "fits:\n"
        "  - linear\n"
        "  - ml\n"
    )

    config = load_config(path)

    assert config["gas"] == "ch4"
    assert config["ground_datasets"] == ["AGAGE", "NOAA_insitu"]
    assert config["fits"] == ["linear", "ml"]


def test_load_config_accepts_string_path(tmp_path):
    path = tmp_path / "config_test.yaml"
    path.write_text("gas: co2\nground_datasets: []\nfits: []\n")

    config = load_config(str(path))

    assert config["gas"] == "co2"
