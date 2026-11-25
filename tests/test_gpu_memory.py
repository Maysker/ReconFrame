from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

import reconframe.features as feature_module
from reconframe.application.workflow import workflow_status
from reconframe.colmap import ColmapInstallation
from reconframe.errors import ColmapError, DatabaseValidationError, GpuOutOfMemoryError, JobCancelledError
from reconframe.features import extract_features
from reconframe.gpu_memory import classify_gpu_failure, gpu_out_of_memory_evidence
from reconframe.inputs.audit import run_audit
from reconframe.stages import StageStore

# Excerpt of the real High v1 feature-extraction log (COLMAP 4.2.0, SiftGPU, RTX 4060 Laptop 8 GB).
SIFTGPU_OOM_LOG = (
    "I20261024 18:13:03.620427 139604598439936 sift.cc:759] Creating SIFT GPU feature extractor\n"
    "CuTexImage::InitTexture2D:\tout of memory\n"
    "\x1b[mCuTexImage::InitTexture2D:\tout of memory\n"
    "FilterH:\tout of memory\n"
    "PyramidCU::GenerateFeatureList:\tout of memory\n"
    "\x1b[0;33mW20261024 18:13:11.322873 139604590047232 feature_extraction.cc:277] "
    "SYNTHETIC_IMAGE_047.JPG FAILURE: Failed to process the image.\n"
)

NOT_GPU_OOM_LOGS = [
    "terminate called after throwing an instance of 'std::bad_alloc'\n  what():  std::bad_alloc\n",
    "W feature_extraction.cc:277] a.jpg FAILURE: Failed to process the image.\n",
    "E image_reader.cc:12] Cannot allocate memory while reading a.jpg\n",
    "Killed\n",
    "E sift.cc:900] SiftGPU not fully supported\nCUDA error at file.cu:10 - invalid device ordinal\n",
    "I patch_match.cc:1] Reading inputs... out of memory budget estimate: 3.2 GB\n",
]


def _log(tmp_path: Path, text: str, name: str = "stage.attempt-01.log") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_siftgpu_and_cuda_out_of_memory_lines_are_recognised(tmp_path: Path) -> None:
    evidence = gpu_out_of_memory_evidence([_log(tmp_path, SIFTGPU_OOM_LOG)])
    assert evidence is not None and evidence["matching_lines"] == 4
    assert evidence["examples"][0] == "CuTexImage::InitTexture2D:\tout of memory"
    patchmatch = _log(tmp_path, "CUDA error at src/colmap/mvs/gpu_mat.h:150 - out of memory\n", "pm.log")
    assert gpu_out_of_memory_evidence([patchmatch])["matching_lines"] == 1


@pytest.mark.parametrize("text", NOT_GPU_OOM_LOGS)
def test_other_failures_are_not_classified_as_gpu_out_of_memory(tmp_path: Path, text: str) -> None:
    log = _log(tmp_path, text)
    assert gpu_out_of_memory_evidence([log]) is None
    original = ColmapError("COLMAP command failed")
    assert classify_gpu_failure(original, [log], "PatchMatch stereo") is original


def test_cancellation_and_missing_logs_keep_the_original_error(tmp_path: Path) -> None:
    log = _log(tmp_path, SIFTGPU_OOM_LOG)
    cancelled = JobCancelledError("cancelled")
    assert classify_gpu_failure(cancelled, [log], "Feature extraction") is cancelled
    original = DatabaseValidationError("differs")
    assert classify_gpu_failure(original, [tmp_path / "absent.log"], "Feature extraction") is original


def test_feature_stage_reports_gpu_out_of_memory_and_still_fails(tmp_path: Path, monkeypatch) -> None:
    """COLMAP exits 0 but processes no image: strict validation still fails; the user sees the VRAM cause."""
    source = tmp_path / "images"
    source.mkdir()
    Image.new("RGB", (20, 12), (10, 20, 30)).save(source / "one.jpg")
    run_audit(source, tmp_path / "audit")
    installation = ColmapInstallation("/fake/colmap", "4.2.0", "COLMAP 4.2.0", "hash", "configured")
    monkeypatch.setattr(feature_module, "discover_colmap", lambda _explicit: installation)

    class OomRunner:
        def __init__(self, root: Path):
            self.root = root
            self.session_logs: list[Path] = []

        def run(self, command: list[str], name: str) -> Path:
            log = self.root / "logs" / f"{name}.attempt-01.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(SIFTGPU_OOM_LOG, encoding="utf-8")
            self.session_logs.append(log)
            Path(command[command.index("--database_path") + 1]).touch()   # empty database, exit status 0
            return log

    monkeypatch.setattr(feature_module, "CommandRunner", OomRunner)
    with pytest.raises(GpuOutOfMemoryError, match="Feature extraction ran out of GPU memory") as raised:
        extract_features(image_directory=source, audit_path=tmp_path / "audit/audit.json", output=tmp_path / "run")
    assert isinstance(raised.value.__cause__, DatabaseValidationError)
    run_root = tmp_path / "run"
    assert not (run_root / "colmap/database.db").exists()
    assert StageStore(run_root / "state/stages.json").get("feature_extraction")["status"] == "failed"
    shown = next(stage for stage in workflow_status(run_root, {}) if stage["name"] == "features")
    assert shown["state"] == "failed"
    assert shown["message"].startswith("GpuOutOfMemoryError: Feature extraction ran out of GPU memory")
    assert "logs/feature_extraction_group_0001.attempt-01.log" in shown["message"]
    assert (run_root / "logs/feature_extraction_group_0001.attempt-01.log").read_text() == SIFTGPU_OOM_LOG


def test_feature_command_failure_does_not_borrow_oom_from_another_group(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "images"
    source.mkdir()
    for name in ("one.jpg", "two.jpg"):
        Image.new("RGB", (20, 12), (10, 20, 30)).save(source / name)
    run_audit(source, tmp_path / "audit")  # No camera identity, so each image gets its own group.
    monkeypatch.setattr(feature_module, "discover_colmap", lambda _: ColmapInstallation(
        "/fake/colmap", "4.2.0", "COLMAP 4.2.0", "hash", "configured",
    ))
    failure = ColmapError("COLMAP command failed due to an invalid device ordinal")

    class Runner:
        def __init__(self, root: Path):
            self.root = root
            self.session_logs: list[Path] = []

        def run(self, _command: list[str], name: str) -> Path:
            log = self.root / "logs" / f"{name}.log"
            self.session_logs.append(log)
            if name.endswith("0001"):
                log.write_text(SIFTGPU_OOM_LOG)
                return log
            log.write_text("CUDA error: invalid device ordinal\n")
            raise failure

    monkeypatch.setattr(feature_module, "CommandRunner", Runner)
    with pytest.raises(ColmapError) as raised:
        extract_features(image_directory=source, audit_path=tmp_path / "audit/audit.json", output=tmp_path / "run")
    assert raised.value is failure
