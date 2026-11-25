import json
from pathlib import Path

from PIL import Image

from reconframe.cli import main


def test_cli_audit(tmp_path: Path, capsys) -> None:
    source = tmp_path / "images"
    source.mkdir()
    Image.new("RGB", (8, 6), (10, 20, 30)).save(source / "one.jpg")
    output = tmp_path / "result"
    assert main(["audit", str(source), "--output", str(output)]) == 0
    assert (output / "audit.json").is_file()
    assert '"decoded_images": 1' in capsys.readouterr().out


def test_empty_standalone_extraction_is_rejected(tmp_path: Path, capsys) -> None:
    source = tmp_path / "images"
    source.mkdir()
    audit = tmp_path / "audit"
    assert main(["audit", str(source), "--output", str(audit)]) == 0
    output = tmp_path / "run"
    assert main(["extract-features", str(source), "--audit", str(audit / "audit.json"), "--output", str(output)]) == 2
    assert "at least one usable photograph" in capsys.readouterr().err
    assert not output.exists()


def test_cli_matching_prints_concise_summary(tmp_path: Path, capsys, monkeypatch) -> None:
    run = tmp_path / "run"
    result = {
        "status": "matching_complete",
        "artifacts": {"matching_diagnostics": "diagnostics/matching.json"},
        "matching": {
            "strategy": "exhaustive",
            "image_count": 2,
            "maximum_possible_pair_count": 1,
            "raw_matched_pair_count": 1,
            "geometrically_verified_pair_count": 1,
            "total_raw_correspondences": 7,
            "total_verified_inliers": 5,
            "per_image_connectivity": [{"name": "must-not-be-printed.jpg"}],
        },
    }
    monkeypatch.setattr("reconframe.cli.run_matching", lambda **_kwargs: result)
    assert main(["match", "--run", str(run)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["matching"]["total_verified_inliers"] == 5
    assert "per_image_connectivity" not in output["matching"]
    assert output["diagnostics"] == "diagnostics/matching.json"
