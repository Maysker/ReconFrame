from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from ..benchmark import summarize_run
from ..audit_result import audit_image_detail, audit_thumbnail_path, load_audit_result
from ..config import config_with_runtime, load_config, load_run_config, reconstruction_config_dict, runtime_config_for, runtime_config_from_dict
from ..dense import prepare_dense_workspace
from ..error_report import describe_error, log_file, read_log
from ..errors import AuditError, JobConflictError, WorkspaceError
from ..features import extract_features
from ..fusion import run_fusion
from ..inputs.audit import AuditSettings, run_audit
from ..inputs.verification import verify_audit
from ..inspector import overview as inspector_overview, sparse_image_payload, sparse_model_payload, stage_commands as inspector_commands, stage_detail as inspector_stage_detail
from ..matching_diagnostics import DatabaseUnavailable, pairs_page
from ..sparse_diagnostics import SparseUnavailable
from ..jobs import JobController
from ..locations import check_run_directory, suggest_locations, validate_new_run_directory
from ..matching import run_matching
from ..metric import run_metric_calibration
from ..orchestration import ReconstructionOrchestrator, note_model_selection, pipeline_state, recover_interrupted_pipeline
from ..patchmatch import run_patchmatch
from ..presets import list_presets, resolve_preset_for_new_run, validate_custom_configuration
from ..result import DEFAULT_PREVIEW_MAX_POINTS, generate_preview, preview_data_path, result_summary
from ..setup import colmap_preflight, requested_gpu_devices, runtime_preflight, setup_preview
from ..sparse import reconstruct_sparse, select_sparse_model
from ..sparse_review import (
    generate_sparse_preview, sparse_model_detail, sparse_preview_data_path,
    sparse_preview_metadata, sparse_review_summary,
)
from ..workspace import prepare_workspace, require_reconstruction_photos, verify_reconstruction_photo_count
from .workflow import DIAGNOSTIC_ARTIFACTS, STAGES, STATE_KEYS, workflow_status


def _registration_summary(root: Path | None, run: dict[str, Any] | None) -> dict[str, Any] | None:
    """Registered vs input photos of the selected sparse model, from the stored diagnostics (read-only)."""
    if root is None or run is None:
        return None
    path = root / run.get("artifacts", {}).get("sparse_diagnostics", "diagnostics/sparse.json")
    try:
        sparse = json.loads(path.read_text(encoding="utf-8"))
        selected = sparse.get("selected_model")
        if selected is None:
            return None
        models = sparse.get("models", [])
        models = models.values() if isinstance(models, dict) else models
        model = next(item for item in models if str(item.get("model_id")) == str(selected))
        registered = int(model["registered_image_count"])
        total = registered + int(model.get("unregistered_image_count", 0))
    except (OSError, ValueError, KeyError, StopIteration, TypeError, AttributeError):
        return None
    return {"model_id": str(selected), "registered": registered, "total": total, "partial": registered < total}


def _align_stage_states(stages: list[dict[str, Any]], pipeline: dict[str, Any], job_active: bool) -> list[dict[str, Any]]:
    """Make stage rows agree with the run's overall state. Presentation only: stored records are not changed.

    - A completed run whose pipeline predates a stage (metric was added later) shows it as not run, not pending.
    - A stage still recorded as running after the process ended (interrupted run) is shown as interrupted.
    """
    status = pipeline.get("status")
    done = set(pipeline.get("completed_stages") or [])
    for stage in stages:
        if stage["name"] == "audit":
            continue
        if status == "completed" and stage["state"] == "pending" and stage["name"] not in done:
            stage.update(state="not_run",
                         message="Not run: this reconstruction was completed before this stage was part of the pipeline")
        elif stage["state"] == "running" and not job_active and status != "running":
            stage.update(state="interrupted", message="Interrupted: ReconFrame stopped while this stage was running")
    return stages


class ReconFrameService:
    def __init__(self, jobs: JobController | None = None):
        self.jobs = jobs or JobController()
        self._run_root: Path | None = None
        self._last_audit: Path | None = None
        self._last_audit_source: Path | None = None
        self._lock = threading.RLock()
        self._preview_preflight_lock = threading.Lock()
        self._preview_preflight: tuple[tuple[str | None, tuple[tuple[str, str], ...]], dict[str, Any]] | None = None

    @property
    def run_root(self) -> Path | None:
        with self._lock:
            return self._run_root

    def _require_idle(self) -> None:
        if self.jobs.snapshot()["active_job"] is not None:
            raise JobConflictError("Cannot change runs while a job is active")

    def open_run(self, run_directory: Path) -> dict[str, Any]:
        self._require_idle()
        try:
            root = run_directory.expanduser().resolve(strict=True)
        except FileNotFoundError as error:
            raise WorkspaceError(f"Reconstruction folder not found: {run_directory}") from error
        if not root.is_dir():
            raise WorkspaceError(f"Not a folder: {root}")
        if not (root / "run.json").is_file():
            raise WorkspaceError(f"Not a ReconFrame run directory: {root}")
        run = json.loads((root / "run.json").read_text(encoding="utf-8"))
        audit_name = run.get("artifacts", {}).get("audit", "input/audit.json")
        audit_path = (root / audit_name).resolve()
        if root != audit_path and root not in audit_path.parents:
            raise WorkspaceError("Run audit artifact path escapes the run directory")
        with self._lock:
            self._run_root = root
            self._last_audit = audit_path
            self._last_audit_source = Path(run["source_root"]).resolve() if run.get("source_root") else None
        recover_interrupted_pipeline(root)
        return self.status()

    def start_audit(
        self,
        image_directory: Path,
        output_directory: Path,
        settings: AuditSettings | None = None,
    ) -> dict[str, Any]:
        source = image_directory.expanduser().resolve(strict=True)
        output = output_directory.expanduser().resolve()
        # Start first: a duplicate/conflicting request must not replace the audit selected by
        # the job that is already running.  The job controller performs the atomic busy check.
        job = self.jobs.start("audit", lambda: run_audit(source, output, settings))
        with self._lock:
            self._last_audit = output / "audit.json"
            self._last_audit_source = source
        return job

    def create_run(
        self,
        *,
        image_directory: Path,
        audit_path: Path | None,
        run_directory: Path,
        config_path: Path | None = None,
        preset_name: str = "Balanced",
        custom_configuration: dict[str, Any] | None = None,
        runtime_configuration: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._require_idle()
        source = image_directory.expanduser().resolve(strict=True)
        audit_file = audit_path.expanduser().resolve(strict=True) if audit_path is not None else self._audit_path()
        audit = json.loads(audit_file.read_text(encoding="utf-8"))
        if Path(audit.get("source_root", "")).resolve() != source:
            raise WorkspaceError("Audit source does not match the selected image directory")
        verify_audit(audit_file)
        run_directory = validate_new_run_directory(run_directory, source)
        if config_path is not None:
            if custom_configuration is not None or preset_name != "Balanced":
                raise WorkspaceError("A configuration file cannot be combined with a preset selection")
            config = load_config(config_path)
            runtime = runtime_config_from_dict(runtime_configuration) if runtime_configuration is not None else runtime_config_for(config)
            preset = {"name": "Custom", "version": 1, "schema_version": 1,
                      "validation_status": "user_defined", "source": "configuration_file"}
        else:
            selection = resolve_preset_for_new_run(preset_name, custom_configuration)
            config = selection["configuration"]
            runtime = (
                runtime_config_from_dict(runtime_configuration)
                if runtime_configuration is not None else runtime_config_for(config)
            )
            preset = selection["preset"]
        config = config_with_runtime(reconstruction_config_dict(config), runtime)
        require_reconstruction_photos(sum(bool(image.get("decode_success")) for image in audit["images"]))
        config.validate_fusion_input()
        colmap = colmap_preflight(runtime.colmap.executable)
        root, run, _manifest = prepare_workspace(
            run_directory,
            audit_path=audit_file,
            audit=audit,
            config=config,
            resume=False,
            preset_metadata=preset,
            runtime_config=runtime,
            resolved_runtime={
                key: value for key, value in colmap.items() if key not in {"available", "message"}
            } if colmap["available"] else None,
        )
        with self._lock:
            self._run_root = root
            self._last_audit = root / run["artifacts"]["audit"]
            self._last_audit_source = source
        return self.status()

    def suggest_locations(self, image_directory: Path) -> dict[str, Any]:
        return suggest_locations(image_directory)

    def check_run_directory(self, run_directory: Path, image_directory: Path) -> dict[str, Any]:
        return check_run_directory(run_directory, image_directory)

    def log_text(self, relative: str) -> dict[str, Any]:
        return read_log(self._root(), relative)

    def log_path(self, relative: str) -> Path:
        return log_file(self._root(), relative)

    def presets(self) -> dict[str, Any]:
        return list_presets()

    def open_audit(self, audit_path: Path) -> dict[str, Any]:
        self._require_idle()
        path = audit_path.expanduser().resolve(strict=True)
        result = load_audit_result(path)
        with self._lock:
            self._last_audit = path
            self._last_audit_source = Path(result["source_root"]).resolve()
        return result

    def _audit_path(self) -> Path:
        with self._lock:
            path = self._last_audit
        if path is None:
            raise WorkspaceError("No photo audit is open")
        return path

    def audit_result(self) -> dict[str, Any]:
        return load_audit_result(self._audit_path(), verify_source=True)

    def audit_image(self, index: int) -> dict[str, Any]:
        return audit_image_detail(self._audit_path(), index)

    def audit_thumbnail(self, index: int) -> Path:
        return audit_thumbnail_path(self._audit_path(), index)

    def audit_status(self) -> dict[str, Any]:
        jobs = self.jobs.snapshot()
        latest = jobs.get("latest_job") or {}
        active = jobs.get("active_job") or {}
        if active.get("stage") == "audit":
            with self._lock:
                source = self._last_audit_source
            return {"available": False, "status": "running", "message": "Photo audit is running",
                    "source_root": str(source) if source else None}
        with self._lock:
            path = self._last_audit
            source = self._last_audit_source
            has_run = self._run_root is not None
        if path is None:
            return {"available": False, "status": "missing" if has_run else "not_started", "message": "This run has no preserved audit artifact" if has_run else "Select a photo folder to start the audit", "source_root": None}
        if not path.is_file():
            if latest.get("stage") == "audit" and latest.get("status") in {"failed", "cancelled"}:
                return {"available": False, "status": latest["status"], "message": latest.get("error") or "Photo audit did not complete",
                        "source_root": str(source) if source else None}
            return {"available": False, "status": "missing", "message": "The expected audit artifact is missing",
                    "source_root": str(source) if source else None}
        try:
            result = load_audit_result(path)
            return {"available": True, "status": result["status"], "message": result["message"], "counts": result["counts"],
                    "source_root": result["source_root"]}
        except (OSError, ValueError, json.JSONDecodeError, AuditError) as error:
            return {"available": False, "status": "invalid", "message": str(error),
                    "source_root": str(source) if source else None}

    def preview_setup(
        self, *, audit_path: Path | None, run_directory: Path, preset_name: str = "Balanced",
        custom_configuration: dict[str, Any] | None = None,
        runtime_configuration: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        audit_file = audit_path.expanduser().resolve(strict=True) if audit_path is not None else self._audit_path()
        audit = json.loads(audit_file.read_text(encoding="utf-8"))
        selection = resolve_preset_for_new_run(preset_name, custom_configuration)
        runtime = (
            runtime_config_from_dict(runtime_configuration)
            if runtime_configuration is not None else runtime_config_for(selection["configuration"])
        )
        executable = runtime.colmap.executable
        devices = requested_gpu_devices(selection["configuration"])
        cache_key = (executable, tuple(sorted(devices.items())))
        # Fast, Balanced and Custom previews often share the same runtime. Reuse discovery for this
        # service session while the executable and requested logical GPU indices remain identical.
        with self._preview_preflight_lock:
            cached = self._preview_preflight
            if cached is None or cached[0] != cache_key:
                cached = (cache_key, runtime_preflight(executable, devices))
                self._preview_preflight = cached
        return setup_preview(
            audit, preset_name, custom_configuration, run_directory, runtime_configuration,
            runtime_resources=cached[1],
        )

    def validate_custom(self, configuration: dict[str, Any]) -> dict[str, Any]:
        value = validate_custom_configuration(configuration)
        return {
            "valid": True, "preset": value["preset"],
            "requested_configuration": value["requested_configuration"],
            "resolved_configuration": value["resolved_configuration"],
        }

    def benchmark_summary(self) -> dict[str, Any]:
        return summarize_run(self._root())

    def result(self) -> dict[str, Any]:
        return result_summary(self._root())

    def create_result_preview(
        self,
        *,
        max_points: int = DEFAULT_PREVIEW_MAX_POINTS,
        force: bool = False,
    ) -> dict[str, Any]:
        self._require_idle()
        with self._lock:
            return generate_preview(self._root(), max_points=max_points, force=force)

    def result_preview_data(self) -> tuple[Path, dict[str, Any]]:
        return preview_data_path(self._root())

    def sparse_review(self) -> dict[str, Any]:
        return sparse_review_summary(self._root())

    def sparse_model(self, model_id: str) -> dict[str, Any]:
        return sparse_model_detail(self._root(), model_id)

    def create_sparse_preview(self, model_id: str) -> dict[str, Any]:
        return generate_sparse_preview(self._root(), model_id)

    def sparse_preview_metadata(self, model_id: str) -> dict[str, Any]:
        return sparse_preview_metadata(self._root(), model_id)

    def sparse_preview_data(self, model_id: str) -> tuple[Path, dict[str, Any]]:
        return sparse_preview_data_path(self._root(), model_id)

    def _root(self) -> Path:
        root = self.run_root
        if root is None:
            raise WorkspaceError("No ReconFrame run is open")
        return root

    def start_stage(self, stage: str) -> dict[str, Any]:
        if stage not in STAGES or stage == "audit":
            raise WorkspaceError(f"Unknown reconstruction stage: {stage}")
        root = self._root()

        def operation() -> Any:
            if stage == "features":
                run = json.loads((root / "run.json").read_text(encoding="utf-8"))
                artifacts = run["artifacts"]
                audit_name = artifacts.get("audit")
                if not audit_name or not (root / audit_name).is_file():
                    raise WorkspaceError("This run has no preserved audit artifact; features cannot be started from the UI")
                return extract_features(
                    image_directory=Path(run["source_root"]),
                    audit_path=root / audit_name,
                    output=root,
                    config_path=root / artifacts["requested_config"],
                    resume=True,
                )
            operations = {
                "matching": run_matching,
                "sparse": reconstruct_sparse,
                "dense_preparation": prepare_dense_workspace,
                "patchmatch": run_patchmatch,
                "fusion": run_fusion,
                "metric": run_metric_calibration,
            }
            return operations[stage](run_directory=root, resume=True)

        return self.jobs.start(stage, operation)

    def start_reconstruction(self, *, resume: bool = False) -> dict[str, Any]:
        root = self._root()
        run = json.loads((root / "run.json").read_text(encoding="utf-8"))
        verify_reconstruction_photo_count(root, run)
        requested_name = run.get("artifacts", {}).get("requested_config")
        if requested_name and (root / requested_name).is_file():
            config = load_run_config(root, run["artifacts"])
            if resume:
                colmap = colmap_preflight(config.colmap.executable)
                if not colmap["available"]:
                    raise WorkspaceError(
                        f"Cannot start reconstruction: {colmap['message']}. "
                        "Configure a COLMAP executable in Reconstruction Setup or add 'colmap' to PATH."
                    )
                if not colmap["cuda"]:
                    raise WorkspaceError(
                        f"Cannot start reconstruction: the COLMAP at {colmap['executable']} was built without CUDA "
                        f"({colmap['banner']}). Use a CUDA-enabled COLMAP."
                    )
            else:
                preflight = runtime_preflight(config.colmap.executable, requested_gpu_devices(config))
                runtime = preflight["runtime"]
                if runtime["status"] == "blocked":
                    raise WorkspaceError("Cannot start reconstruction: " + "; ".join(runtime["blocking_reasons"]))
                resolved_name = run.get("artifacts", {}).get("resolved_runtime")
                resolved_path = root / resolved_name if resolved_name else None
                prior = json.loads(resolved_path.read_text(encoding="utf-8")).get("colmap", {}) \
                    if resolved_path is not None and resolved_path.is_file() else {}
                current = preflight["colmap"]
                if prior.get("sha256") and (
                    prior.get("sha256") != current.get("sha256")
                    or prior.get("executable") != current.get("executable")
                ):
                    raise WorkspaceError(
                        "Cannot start reconstruction: the detected COLMAP executable differs from the identity "
                        "recorded when this run was created"
                    )
        return self.jobs.start(
            "reconstruction",
            lambda: ReconstructionOrchestrator(root).run(resume=resume),
        )

    def select_model(self, model_id: str) -> dict[str, Any]:
        self._require_idle()
        select_sparse_model(run_directory=self._root(), model_id=model_id)
        note_model_selection(self._root(), model_id)
        return self.status()

    def cancel(self) -> dict[str, Any]:
        return self.jobs.cancel()

    def status(self) -> dict[str, Any]:
        root = self.run_root
        jobs = self.jobs.snapshot()
        run = None
        if root is not None and (root / "run.json").is_file():
            run = json.loads((root / "run.json").read_text(encoding="utf-8"))
        preset = None
        requested_configuration = None
        configuration = None
        requested_runtime = None
        resolved_runtime = None
        if run is not None:
            preset = run.get("preset") or {
                "name": "Custom", "version": None, "schema_version": None,
                "validation_status": "legacy", "legacy": True,
                "description": "This run predates preset metadata; its stored configuration is shown unchanged.",
            }
            resolved_name = run.get("artifacts", {}).get("resolved_config", "config/resolved.json")
            resolved_path = root / resolved_name
            requested_name = run.get("artifacts", {}).get("requested_config", "config/requested.json")
            requested_path = root / requested_name
            if requested_path.is_file():
                requested_configuration = json.loads(requested_path.read_text(encoding="utf-8"))
            stored = resolved_path if resolved_path.is_file() else requested_path
            if stored.is_file():
                configuration = json.loads(stored.read_text(encoding="utf-8"))
            requested_runtime_name = run.get("artifacts", {}).get("requested_runtime")
            resolved_runtime_name = run.get("artifacts", {}).get("resolved_runtime")
            if requested_runtime_name and (root / requested_runtime_name).is_file():
                requested_runtime = json.loads((root / requested_runtime_name).read_text(encoding="utf-8"))
            else:
                requested_value = json.loads(requested_path.read_text(encoding="utf-8")) if requested_path.is_file() else {}
                requested_runtime = {"schema_version": 1, "colmap": requested_value.get("colmap", {"executable": None})}
            if resolved_runtime_name and (root / resolved_runtime_name).is_file():
                resolved_runtime = json.loads((root / resolved_runtime_name).read_text(encoding="utf-8"))
            elif isinstance(configuration, dict) and "colmap" in configuration:
                resolved_runtime = {"schema_version": 1, "colmap": configuration["colmap"]}
            if isinstance(configuration, dict):
                configuration = {key: value for key, value in configuration.items() if key != "colmap"}
            if isinstance(requested_configuration, dict):
                requested_configuration = {
                    key: value for key, value in requested_configuration.items() if key != "colmap"
                }
        output_artifact = None
        if run is not None:
            cloud_name = run.get("artifacts", {}).get("point_cloud", "outputs/cloud.ply")
            if (root / cloud_name).is_file():
                output_artifact = cloud_name
        pipeline = pipeline_state(root) if root is not None and run is not None else {
            "schema_version": 1, "status": "idle", "current_stage": None,
            "completed_stages": [], "next_stage": None, "started_at": None,
            "finished_at": None, "elapsed_seconds": 0.0, "total_elapsed_seconds": 0.0,
            "message": "No reconstruction run is open", "error": None,
        }
        workflow_jobs = jobs
        if (jobs.get("active_job") or {}).get("stage") == "reconstruction" and pipeline.get("current_stage"):
            workflow_jobs = dict(jobs)
            workflow_jobs["active_job"] = {**jobs["active_job"], "stage": pipeline["current_stage"]}
        return {
            "application": "ReconFrame",
            "run_directory": str(root) if root else None,
            "run_status": run.get("status") if run else None,
            "source_root": run.get("source_root") if run else None,
            "preset": preset,
            "requested_configuration": requested_configuration,
            "resolved_configuration": configuration,
            "requested_runtime_configuration": requested_runtime,
            "resolved_runtime": resolved_runtime,
            "output_artifact": output_artifact,
            "audit": self.audit_status(),
            "pipeline": pipeline,
            "registration": _registration_summary(root, run),
            "pipeline_error": describe_error(pipeline.get("error"), pipeline.get("current_stage"), root)
            if root is not None and pipeline.get("status") in {"failed", "cancelled"} else None,
            "stages": _align_stage_states(workflow_status(root, workflow_jobs), pipeline, jobs.get("active_job") is not None),
            **jobs,
        }

    def diagnostics(self, stage: str) -> dict[str, Any]:
        if stage not in STAGES:
            raise WorkspaceError(f"Unknown stage: {stage}")
        root = self._root()
        run = json.loads((root / "run.json").read_text(encoding="utf-8"))
        artifact_key = DIAGNOSTIC_ARTIFACTS.get(stage)
        relative = run.get("artifacts", {}).get(artifact_key or "")
        if not relative:
            state_path = root / run["artifacts"].get("stage_state", "state/stages.json")
            state = json.loads(state_path.read_text(encoding="utf-8")).get("stages", {}).get(STATE_KEYS.get(stage, ""), {})
            if state.get("details") is None:
                raise WorkspaceError(f"Diagnostics are not available for {stage}")
            return {"stage": stage, "path": None, "diagnostics": state["details"]}
        path = root / relative
        if not path.is_file():
            raise WorkspaceError(f"Diagnostics are not available for {stage}")
        return {"stage": stage, "path": relative, "diagnostics": json.loads(path.read_text(encoding="utf-8"))}

    def inspector(self) -> dict[str, Any]:
        """Read-only overview of the open run for the Pipeline Inspector."""
        root = self._root()
        return inspector_overview(root, self.status()["stages"])

    def inspector_stage(self, stage: str) -> dict[str, Any]:
        """Read-only detail of one stage of the open run: stored records, commands, diagnostics, artifacts, logs."""
        root = self._root()
        row = next((item for item in self.status()["stages"] if item["name"] == stage), None)
        if row is None:
            raise WorkspaceError(f"Unknown stage: {stage}")
        return inspector_stage_detail(root, stage, row)

    def inspector_pairs(self, *, offset: int, limit: int, sort: str, image: str | None) -> dict[str, Any]:
        """One page of image pairs from the open run's COLMAP database (read-only, integer columns only)."""
        root = self._root()
        run = json.loads((root / "run.json").read_text(encoding="utf-8"))
        artifacts = run.get("artifacts", {})
        commands = inspector_commands(root, artifacts, "matching")["items"]
        try:
            return pairs_page(root, artifacts.get("database", "colmap/database.db"),
                              commands[-1]["argv"] if commands else None,
                              offset=offset, limit=limit, sort=sort, image=image)
        except (DatabaseUnavailable, ValueError) as error:
            raise WorkspaceError(str(error)) from error

    def inspector_sparse_model(self, model_id: str) -> dict[str, Any]:
        """Diagnostics of one sparse model of the open run, read from its COLMAP files (read-only)."""
        try:
            return sparse_model_payload(self._root(), model_id)
        except (SparseUnavailable, ValueError, OSError) as error:
            raise WorkspaceError(str(error)) from error

    def inspector_sparse_image(self, model_id: str, image: str) -> dict[str, Any]:
        """Diagnostics of one registered image of a sparse model of the open run (read-only)."""
        try:
            return sparse_image_payload(self._root(), model_id, image)
        except (SparseUnavailable, ValueError, OSError) as error:
            raise WorkspaceError(str(error)) from error

    def open_output_location(self) -> dict[str, str]:
        root = self._root()
        run = json.loads((root / "run.json").read_text(encoding="utf-8"))
        cloud = root / run.get("artifacts", {}).get("point_cloud", "outputs/cloud.ply")
        target = cloud.parent if cloud.exists() else root
        if sys.platform.startswith("linux"):
            command = ["xdg-open", str(target)]
        elif sys.platform == "darwin":
            command = ["open", str(target)]
        elif os.name == "nt":
            command = ["explorer", str(target)]
        else:
            raise WorkspaceError("Opening the output location is unsupported on this platform")
        subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"path": str(target)}
