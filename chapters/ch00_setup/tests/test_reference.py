"""Reference tests for Chapter 00: track recommendations follow the documented hardware rules."""

from omni.cli.doctor import recommend_track


def test_no_gpu_means_laptop_track():
    assert recommend_track([])["id"] == "laptop"


def test_one_big_gpu_means_single_gpu_track():
    assert recommend_track([24.0])["id"] == "single_gpu"


def test_small_gpu_still_means_laptop_track():
    assert recommend_track([8.0])["id"] == "laptop"


def test_several_big_gpus_mean_scale_up_track():
    assert recommend_track([80.0] * 8)["id"] == "scale_up"
