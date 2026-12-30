"""Equivalence checks for Chapter 10, with 2 (and 4) CPU processes joined by gloo."""

import pytest

from omni.train.distributed.cp import cp_matches_full
from omni.train.distributed.ddp import ddp_matches_single
from omni.train.distributed.ep import ep_matches_local
from omni.train.distributed.fsdp import fsdp_round_trip
from omni.train.distributed.launch import collectives_demo, simulate
from omni.train.distributed.pp import pp_matches_sequential
from omni.train.distributed.tp import tp_matches_dense


def test_collectives_on_two_ranks():
    first, second = simulate(collectives_demo, 2)
    assert first["all-reduce"] == second["all-reduce"] == [4.0, 6.0]
    assert first["reduce-scatter"] == [6.0, 8.0] and second["reduce-scatter"] == [10.0, 12.0]
    assert first["all-to-all"] == [0.0, 10.0] and second["all-to-all"] == [1.0, 11.0]


@pytest.mark.parametrize("world", [2, 4])
def test_ddp_gradients_equal_single_process_gradients(world):
    assert all(simulate(ddp_matches_single, world))


def test_fsdp_sharded_state_dict_round_trip_equals_full(tmp_path):
    results = simulate(fsdp_round_trip, 2, str(tmp_path))
    assert all(same for same, _ in results) and all(share == 0.5 for _, share in results)


@pytest.mark.parametrize("world", [2, 4])
def test_tensor_parallel_equals_dense(world):
    assert all(simulate(tp_matches_dense, world))


def test_one_f_one_b_pipeline_equals_sequential():
    assert all(simulate(pp_matches_sequential, 2))


@pytest.mark.parametrize("world", [2, 4])
def test_ring_attention_equals_full_attention(world):
    assert all(simulate(cp_matches_full, world))


@pytest.mark.parametrize("world", [2, 4])
def test_expert_parallel_moe_equals_local_moe(world):
    assert all(simulate(ep_matches_local, world))


def test_a_crashed_rank_fails_fast(tmp_path):
    """A rank that raises stops the whole run within seconds, not after the timeout."""
    import time

    from omni.train.distributed.launch import run_rank

    start = time.perf_counter()
    with pytest.raises(RuntimeError, match="failed or hung"):
        simulate(run_rank, 2, str(tmp_path / "missing.toml"), timeout=600)
    assert time.perf_counter() - start < 60
