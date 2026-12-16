"""Command-line behaviour of scripts/run_cohort.py on fake output trees (no data, no weights)."""

import argparse
import importlib.util
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from petct.utils.progress import Progress, duration, estimate

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_cohort.py"
spec = importlib.util.spec_from_file_location("run_cohort_cli", SCRIPT)
run_cohort = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cohort)


def subcommands():
    parser = run_cohort.build_parser()
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return parser, action.choices


def run_script(*args):
    """Run the script in a fresh interpreter and report whether torch got imported."""
    code = (
        "import runpy, sys\n"
        f"sys.argv = [{str(SCRIPT)!r}, *{list(args)!r}]\n"
        "try:\n"
        f"    runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\n"
        "except SystemExit as stop:\n"
        "    assert stop.code in (None, 0), stop.code\n"
        "print('TORCH_IMPORTED' if 'torch' in sys.modules else 'TORCH_FREE')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True
    )
    return done.stdout


def test_every_subcommand_and_option_has_help():
    parser, choices = subcommands()
    assert set(choices) == set(run_cohort.COMMANDS)
    assert "status" in parser.format_help() and "locate-fp" in parser.format_help()
    for name, sub in choices.items():
        for action in sub._actions:
            assert action.help, f"{name} {action.option_strings} has no help"
        assert sub.description
    train_help = " ".join(choices["train"].format_help().split())
    assert "--epochs EPOCHS training epochs (default: 40)" in train_help
    assert "(default: 8)" in train_help
    assert "--threads" in choices["evaluate"].format_help()
    args = parser.parse_args(["evaluate", "--run", "r"])
    assert args.threads == 4


def test_help_runs_without_importing_torch():
    assert run_script("--help").strip().endswith("TORCH_FREE")
    assert run_script("evaluate", "--help").strip().endswith("TORCH_FREE")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def fake_prepared(outputs):
    counts = {p: {"patients": n, "studies": n} for p, n in (("train", 2), ("validation", 1))}
    write(outputs / "splits.json", {"counts": counts, "partitions": {}})
    for token, partition in (("a", "train"), ("b", "train"), ("c", "validation")):
        write(outputs / "cases" / f"patient_{token}" / "meta.json", {"partition": partition})


def fake_run(outputs, name="r1", epochs=4, done=4):
    run_dir = outputs / "runs" / name
    model = {
        "modality": "pet_ct",
        "channels": [4, 8],
        "patch_size": [16, 16, 16],
        "batch_size": 2,
        "epochs": epochs,
        "learning_rate": 0.001,
        "seed": 1,
    }
    config = {"model": model, "steps_per_epoch": 3, "validate_every": 2}
    write(run_dir / "config.json", config)
    history = [{"epoch": e, "of": epochs} for e in range(1, done + 1)]
    for record in history[1::2]:
        record["mean_case_dice"] = record["epoch"] / 10
    write(run_dir / "history.json", history)
    (run_dir / "best.pt").write_bytes(b"not a checkpoint")
    return run_dir


def status(outputs, capsys):
    run_cohort.main(["status", "--outputs", str(outputs)])
    return capsys.readouterr().out


def test_status_on_an_empty_folder_says_prepare(tmp_path, capsys):
    out = status(tmp_path, capsys)
    assert "[ ] splits" in out
    assert out.strip().splitlines()[-1].startswith("next: python scripts/run_cohort.py prepare")


def test_status_after_prepare_says_train(tmp_path, capsys):
    fake_prepared(tmp_path)
    out = status(tmp_path, capsys)
    assert "prepared cases: train 2, validation 1, test 0; 0 failed" in out
    assert "run_cohort.py train" in out.strip().splitlines()[-1]


def test_status_resumes_an_unfinished_run_with_its_settings(tmp_path, capsys):
    fake_prepared(tmp_path)
    fake_run(tmp_path, done=2)
    out = status(tmp_path, capsys)
    assert "training: 2/4 epochs, best validation Dice 0.200" in out
    last = out.strip().splitlines()[-1]
    assert "train" in last and "--run r1" in last and "--epochs 4" in last
    assert "--channels 4 8" in last and "resumes" in last


def test_status_after_evaluate_walks_the_remaining_steps(tmp_path, capsys):
    fake_prepared(tmp_path)
    run_dir = fake_run(tmp_path)
    write(run_dir / "validation_tuning.json", {"model_threshold": 0.5, "suv_threshold": 4.0})
    out = status(tmp_path, capsys)
    assert "thresholds (validation): model 0.5, SUV 4.0" in out
    assert out.strip().splitlines()[-1].endswith("--run r1 --test  # scores the test set once")
    write(run_dir / "test_results.json", {})
    out = status(tmp_path, capsys)
    assert "test set: scored once - do not rescore" in out
    assert (
        out.strip()
        .splitlines()[-1]
        .endswith("postprocess --outputs " + tmp_path.as_posix() + " --run r1")
    )
    write(run_dir / "postprocess_tuning.json", {"chosen": [0.0, 0.0]})
    write(run_dir / "fp_regions_validation.json", {})
    write(run_dir / "dice_scope_validation.json", {})
    out = status(tmp_path, capsys)
    assert "no filtering chosen" in out
    assert out.strip().splitlines()[-1] == "next: nothing left to run"


def test_status_does_not_import_torch(tmp_path):
    fake_prepared(tmp_path)
    fake_run(tmp_path)
    out = run_script("status", "--outputs", str(tmp_path))
    assert "next: " in out and out.strip().endswith("TORCH_FREE")


def test_postprocess_before_evaluate_exits_2_with_a_hint(tmp_path, capsys):
    fake_prepared(tmp_path)
    fake_run(tmp_path)
    with pytest.raises(SystemExit) as stop:
        run_cohort.main(["postprocess", "--outputs", str(tmp_path), "--run", "r1"])
    assert stop.value.code == 2
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1
    assert "validation_tuning.json not found" in err and "run_cohort.py evaluate" in err


def test_missing_prerequisites_fail_before_loading_weights(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(run_cohort, "load_model", lambda *_: pytest.fail("loaded weights"))
    with pytest.raises(SystemExit) as stop:
        run_cohort.main(["evaluate", "--outputs", str(tmp_path), "--run", "r1"])
    assert stop.value.code == 2 and "best.pt not found" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stop:
        run_cohort.main(["train", "--outputs", str(tmp_path), "--run", "r1"])
    assert stop.value.code == 2 and "no prepared train cases" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stop:
        run_cohort.main(["prepare", "--outputs", str(tmp_path), "--root", str(tmp_path / "d")])
    assert stop.value.code == 2 and "cohort.json not found" in capsys.readouterr().err
    fake_run(tmp_path)
    write(tmp_path / "runs" / "r1" / "validation_tuning.json", {"model_threshold": 0.5})
    with pytest.raises(SystemExit) as stop:
        run_cohort.main(["locate-fp", "--outputs", str(tmp_path), "--run", "r1"])
    assert stop.value.code == 2 and "postprocess_tuning.json not found" in capsys.readouterr().err


def test_force_archives_the_earlier_test_result(tmp_path, monkeypatch):
    fake_prepared(tmp_path)
    run_dir = fake_run(tmp_path)
    write(run_dir / "validation_tuning.json", {"model_threshold": 0.5, "suv_threshold": 4.0})
    write(run_dir / "test_results.json", {"first": True})
    write(tmp_path / "cases" / "patient_t" / "meta.json", {"partition": "test"})
    monkeypatch.setattr(run_cohort, "set_threads", lambda threads: None)
    monkeypatch.setattr(run_cohort, "load_model", lambda _: (None, None, {"epoch": 4}))
    monkeypatch.setattr(run_cohort, "score_test", lambda *_: {"model": 1, "baseline": 2})
    argv = ["evaluate", "--outputs", str(tmp_path), "--run", "r1", "--test"]
    with pytest.raises(SystemExit, match="already been scored"):
        run_cohort.main(argv)
    assert json.loads((run_dir / "test_results.json").read_text()) == {"first": True}
    run_cohort.main([*argv, "--force"])
    archived = list(run_dir.glob("test_results.*.json"))
    assert len(archived) == 1
    assert json.loads(archived[0].read_text()) == {"first": True}
    assert json.loads((run_dir / "test_results.json").read_text()) == {"model": 1, "baseline": 2}


def test_test_scoring_needs_prepared_test_cases(tmp_path, monkeypatch, capsys):
    fake_prepared(tmp_path)
    run_dir = fake_run(tmp_path)
    write(run_dir / "validation_tuning.json", {"model_threshold": 0.5, "suv_threshold": 4.0})
    monkeypatch.setattr(run_cohort, "load_model", lambda _: pytest.fail("model loaded"))
    with pytest.raises(SystemExit) as stop:
        run_cohort.main(["evaluate", "--outputs", str(tmp_path), "--run", "r1", "--test"])
    assert stop.value.code == 2 and "no prepared test cases" in capsys.readouterr().err
    assert not (run_dir / "test_results.json").exists()


def test_archive_name_carries_the_utc_timestamp(tmp_path):
    path = tmp_path / "test_postprocess.json"
    path.write_text("{}")
    moved = run_cohort.archive(path, now=datetime(2026, 12, 9, 8, 30, 5, tzinfo=UTC))
    assert moved.name == "test_postprocess.20261209T083005Z.json" and not path.exists()


def test_config_differences_name_each_differing_field():
    pytest.importorskip("torch")
    pytest.importorskip("monai")
    from petct.models.unet import UNetConfig
    from petct.training.streaming import StreamingConfig, config_differences, same_run

    saved = StreamingConfig(model=UNetConfig(epochs=40)).model_dump()
    now = StreamingConfig(model=UNetConfig(epochs=100), workers=1, positive_fraction=0.25)
    differences = config_differences(saved, now.model_dump())
    assert differences == [
        "model.epochs: saved 40, now 100",
        "positive_fraction: saved 0.5, now 0.25",
    ]
    assert not same_run(saved, now.model_dump())
    assert same_run(saved, {**saved, "workers": 1, "cpu_threads": 2})


class FakeClock:
    def __init__(self, times):
        self.times = iter(times)

    def __call__(self):
        return next(self.times)


def test_progress_reports_elapsed_and_median_eta():
    progress = Progress(56, "validation", clock=FakeClock([0, 20, 41, 250]))
    assert progress.line("p1") == "[1/56] validation p1 20 s | elapsed 20s | ETA ~18m"
    assert progress.line("p2") == "[2/56] validation p2 21 s | elapsed 41s | ETA ~18m"
    # median of 20, 21, 209 s is 21 s; 53 left -> 1113 s
    assert progress.line("p3", "dice=0.5") == (
        "[3/56] validation p3 209 s | elapsed 4m10s | ETA ~19m | dice=0.5"
    )


def test_progress_last_item_and_formats():
    progress = Progress(1, "test", clock=FakeClock([0, 5]))
    assert progress.line("x").endswith("ETA done")
    assert duration(42) == "42s" and duration(250) == "4m10s" and duration(3720) == "1h02m"
    assert estimate(40) == "~40s" and estimate(900) == "~15m" and estimate(3900) == "~1h05m"


def test_progress_step_prints(capsys):
    Progress(2, "validation", clock=FakeClock([0, 3])).step("t")
    assert capsys.readouterr().out == "[1/2] validation t 3 s | elapsed 3s | ETA ~3s\n"
