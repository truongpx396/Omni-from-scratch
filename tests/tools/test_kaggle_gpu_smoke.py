"""Tests for tools/kaggle_gpu_smoke.py (offline: nothing is pushed to Kaggle)."""

import json

import kaggle_gpu_smoke as kgs


def test_kernel_metadata_asks_for_gpu_and_internet(tmp_path):
    kgs.build_kernel(tmp_path, "learner", "abc123")
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "learner/omni-from-scratch-gpu-smoke"
    assert meta["enable_gpu"] is True and meta["enable_internet"] is True
    assert meta["is_private"] is True and meta["kernel_type"] == "script"
    # Kaggle rejects a push (HTTP 400) when the title does not slug to the id's slug.
    assert meta["title"].lower().replace(" ", "-") == meta["id"].split("/")[1]


def test_runner_is_valid_python_and_pins_the_commit(tmp_path):
    kgs.build_kernel(tmp_path, "learner", "abc123", tests="tests/gpu", markers="gpu")
    source = (tmp_path / "run.py").read_text(encoding="utf-8")
    compile(source, "run.py", "exec")
    assert "'abc123'" in source and "'tests/gpu'" in source and "'gpu'" in source


def test_status_parsing_covers_old_and_new_cli_wording():
    assert kgs.parse_status('learner/x has status "complete"') == "complete"
    assert kgs.parse_status('learner/x has status "KernelWorkerStatus.COMPLETE"') == "complete"
    assert kgs.parse_status('learner/x has status "KernelWorkerStatus.ERROR"') == "error"
    assert kgs.parse_status('learner/x has status "cancelAcknowledged"') == "cancelled"
    assert kgs.parse_status('learner/x has status "KernelWorkerStatus.RUNNING"') == "running"
    assert kgs.parse_status('learner/x has status "queued"') == "running"


def test_report_reads_the_kernel_summary(tmp_path):
    assert kgs.report(tmp_path) == (False, "no summary.json in the kernel output (see the log)")
    summary = {
        "ref": "abc1234567890",
        "returncode": 0,
        "python": "3.11.13",
        "torch": "2.8.0",
        "gpu": "Tesla T4",
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    passed, line = kgs.report(tmp_path)
    assert passed and "Tesla T4" in line and "passed" in line


def test_dry_run_writes_the_kernel_without_pushing(tmp_path, capsys):
    assert kgs.main(["--ref", "abc", "--work", str(tmp_path), "--dry-run"]) == 0
    assert (tmp_path / "kernel" / "run.py").exists()
    assert "kaggle kernels push" in capsys.readouterr().out
