"""
src/hf_sync.py — Disconnect-resilient Hugging Face Hub checkpoint/log sync & auto-resume.

Provides:
  - HFCheckpointAndLogCallback: TrainerCallback that writes local metrics.jsonl/config.json,
    asynchronously uploads checkpoint-<step>/ (including difficulty_cache.json when supplied),
    atomically updates <stage_name>/latest_checkpoint.json, prunes old remote checkpoints,
    periodically syncs logs/TensorBoard, and flushes logs on train end or SIGTERM/SIGINT.
  - maybe_resume_from_hub(): Detects latest_checkpoint.json on the runs dataset repo, compares
    against any local checkpoints, downloads the newest resumable checkpoint (+ difficulty_cache),
    and returns the local checkpoint directory path (or None).
  - sync_logs_to_hub(): Uploads run logs and optional TensorBoard events to the runs dataset repo.
  - upload_merged_model(): Publishes a merged bf16 model directory + zipped logs to a model repo.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import re
import shutil
import signal
import tempfile
import threading
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

logger = logging.getLogger(__name__)

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_token(token: Optional[str] = None) -> Optional[str]:
    tok = (token if token is not None else os.environ.get("HF_TOKEN", "")).strip()
    return tok or None


def _get_api(token: Optional[str] = None):
    from huggingface_hub import HfApi

    resolved = _resolve_token(token)
    return HfApi(token=resolved), resolved


def _ensure_repo(api, repo_id: str, repo_type: str = "dataset", private: bool = False) -> None:
    api.create_repo(
        repo_id=repo_id,
        repo_type=repo_type,
        private=bool(private),
        exist_ok=True,
    )


def _step_from_ckpt_name(name: str) -> int:
    m = _CKPT_RE.match(name)
    return int(m.group(1)) if m else -1


def _find_latest_local_checkpoint(checkpoints_dir: str | Path) -> Tuple[Optional[Path], int]:
    root = Path(checkpoints_dir)
    if not root.is_dir():
        return None, -1
    best_path: Optional[Path] = None
    best_step = -1
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        step = _step_from_ckpt_name(entry.name)
        if step < 0:
            continue
        # Only treat as resumable if trainer_state.json exists (or adapter/model weights exist)
        if (entry / "trainer_state.json").is_file() or (entry / "adapter_config.json").is_file():
            if step > best_step:
                best_step = step
                best_path = entry
    return best_path, best_step


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _build_logs_zip(logs_dir: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(logs_dir.rglob("*")):
            if not fp.is_file():
                continue
            if ".tmp." in fp.name or "__pycache__" in fp.parts:
                continue
            zf.write(fp, fp.relative_to(logs_dir))
    return dest


def sync_logs_to_hub(
    runs_repo: str,
    stage_name: str,
    run_log_dir: str,
    tb_dir: Optional[str] = None,
    token: Optional[str] = None,
    private: bool = False,
) -> bool:
    """Upload run logs and optional TensorBoard event files to the HF dataset runs repo."""
    if not runs_repo or not stage_name:
        return False
    tok = _resolve_token(token)
    if not tok:
        logger.debug("sync_logs_to_hub skipped: HF_TOKEN unset.")
        return False

    try:
        api, _ = _get_api(tok)
        _ensure_repo(api, runs_repo, repo_type="dataset", private=private)

        log_path = Path(run_log_dir) if run_log_dir else None
        if log_path and log_path.is_dir():
            api.upload_folder(
                folder_path=str(log_path),
                path_in_repo=f"{stage_name}/logs",
                repo_id=runs_repo,
                repo_type="dataset",
                commit_message=f"Sync logs for {stage_name} ({_utc_now()})",
                ignore_patterns=["*.tmp.*", "__pycache__/*", "*.pyc", "eval_*/videos/*"],
            )

        if tb_dir:
            tb_path = Path(tb_dir)
            if tb_path.is_dir() and any(tb_path.rglob("events.out.tfevents.*")):
                api.upload_folder(
                    folder_path=str(tb_path),
                    path_in_repo=f"{stage_name}/tb",
                    repo_id=runs_repo,
                    repo_type="dataset",
                    commit_message=f"Sync TensorBoard for {stage_name} ({_utc_now()})",
                    ignore_patterns=["*.tmp.*", "__pycache__/*"],
                )
        return True
    except Exception as exc:
        logger.warning("sync_logs_to_hub(%s/%s) failed: %s", runs_repo, stage_name, exc)
        return False


def upload_merged_model(
    merged_dir: str,
    model_repo: str,
    log_dir: Optional[str] = None,
    token: Optional[str] = None,
    private: bool = False,
    commit_message: Optional[str] = None,
) -> bool:
    """Upload a merged bf16 model directory (plus zipped logs/configs) to an HF model repo."""
    if not model_repo or not merged_dir:
        logger.warning("upload_merged_model skipped: missing model_repo or merged_dir.")
        return False
    mpath = Path(merged_dir)
    if not mpath.is_dir():
        raise FileNotFoundError(f"Merged model directory not found: {merged_dir}")

    tok = _resolve_token(token)
    if not tok:
        raise ValueError("HF_TOKEN is required for upload_merged_model().")

    api, _ = _get_api(tok)
    _ensure_repo(api, model_repo, repo_type="model", private=private)
    stamp = _utc_now()
    msg = commit_message or f"Upload merged bf16 model ({stamp})"

    logger.info("Uploading merged model %s -> https://huggingface.co/%s ...", merged_dir, model_repo)
    api.upload_folder(
        folder_path=str(mpath),
        repo_id=model_repo,
        repo_type="model",
        commit_message=msg,
        ignore_patterns=[
            "optimizer.pt",
            "**/optimizer.pt",
            "scheduler.pt",
            "**/scheduler.pt",
            "rng_state.pth",
            "**/rng_state.pth",
            "checkpoint-*",
            "checkpoint-*/**",
            "runs",
            "runs/**",
            "__pycache__/*",
            "*.pyc",
            "*.tmp.*",
        ],
    )

    if log_dir:
        lpath = Path(log_dir)
        if lpath.is_dir():
            with tempfile.TemporaryDirectory(prefix="hf_logs_zip_") as tmp:
                zip_path = Path(tmp) / "logs.zip"
                _build_logs_zip(lpath, zip_path)
                api.upload_file(
                    path_or_fileobj=str(zip_path),
                    path_in_repo="training_logs/logs.zip",
                    repo_id=model_repo,
                    repo_type="model",
                    commit_message=f"Upload training logs archive ({stamp})",
                )
            for fname in ("launch_config.txt", "config.json", "metrics.jsonl"):
                fp = lpath / fname
                if fp.is_file():
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=f"training_logs/{fname}",
                        repo_id=model_repo,
                        repo_type="model",
                        commit_message=f"Upload {fname} ({stamp})",
                    )
    logger.info("Model upload complete: https://huggingface.co/%s", model_repo)
    return True


def _prune_remote_checkpoints(api, runs_repo: str, stage_name: str, keep_n: int) -> None:
    if keep_n <= 0:
        return
    try:
        prefix = f"{stage_name}/checkpoints/"
        files = api.list_repo_files(repo_id=runs_repo, repo_type="dataset")
        ckpt_names = set()
        for f in files:
            if not f.startswith(prefix):
                continue
            rest = f[len(prefix):]
            if "/" in rest:
                cname = rest.split("/", 1)[0]
                if _step_from_ckpt_name(cname) >= 0:
                    ckpt_names.add(cname)

        ordered = sorted(ckpt_names, key=_step_from_ckpt_name)
        to_delete = ordered[:-keep_n] if len(ordered) > keep_n else []
        for cname in to_delete:
            folder_path = f"{stage_name}/checkpoints/{cname}"
            logger.info("Pruning old remote checkpoint: %s/%s", runs_repo, folder_path)
            api.delete_folder(
                path_in_repo=folder_path,
                repo_id=runs_repo,
                repo_type="dataset",
                commit_message=f"Prune old checkpoint {cname} (keep={keep_n})",
            )
    except Exception as exc:
        logger.warning("Remote checkpoint pruning skipped for %s/%s: %s", runs_repo, stage_name, exc)


def maybe_resume_from_hub(
    runs_repo: str,
    stage_name: str,
    local_checkpoints_dir: str,
    token: Optional[str] = None,
    difficulty_cache_path: Optional[str] = None,
    run_log_dir: Optional[str] = None,
) -> Optional[str]:
    """
    Check both local disk and HF Hub runs_repo for the newest resumable checkpoint.

    Returns the absolute path to the local checkpoint-<step> directory to pass to
    `trainer.train(resume_from_checkpoint=...)`, or None to start fresh.
    """
    local_dir = Path(local_checkpoints_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    local_ckpt, local_step = _find_latest_local_checkpoint(local_dir)

    tok = _resolve_token(token)
    if not runs_repo or not stage_name or not tok:
        return str(local_ckpt.resolve()) if local_ckpt is not None else None

    try:
        from huggingface_hub import hf_hub_download, snapshot_download

        pointer_in_repo = f"{stage_name}/latest_checkpoint.json"
        try:
            pointer_file = hf_hub_download(
                repo_id=runs_repo,
                filename=pointer_in_repo,
                repo_type="dataset",
                token=tok,
            )
        except Exception as exc:
            logger.info(
                "No remote checkpoint pointer found at %s/%s (%s); using local=%s",
                runs_repo,
                pointer_in_repo,
                type(exc).__name__,
                local_ckpt,
            )
            return str(local_ckpt.resolve()) if local_ckpt is not None else None

        with open(pointer_file, "r", encoding="utf-8") as f:
            pointer = json.load(f)

        remote_ckpt_name = str(pointer.get("checkpoint", "")).strip()
        remote_step = int(pointer.get("step", _step_from_ckpt_name(remote_ckpt_name)))
        if not remote_ckpt_name or _step_from_ckpt_name(remote_ckpt_name) < 0:
            logger.warning("Invalid latest_checkpoint.json payload: %s", pointer)
            return str(local_ckpt.resolve()) if local_ckpt is not None else None

        if local_ckpt is not None and local_step >= remote_step:
            logger.info(
                "Local checkpoint %s (step=%d) >= remote %s (step=%d); resuming locally.",
                local_ckpt.name,
                local_step,
                remote_ckpt_name,
                remote_step,
            )
            return str(local_ckpt.resolve())

        logger.info(
            "Downloading remote checkpoint %s (step=%d) from %s/%s ...",
            remote_ckpt_name,
            remote_step,
            runs_repo,
            stage_name,
        )
        remote_subdir = f"{stage_name}/checkpoints/{remote_ckpt_name}"
        with tempfile.TemporaryDirectory(prefix="hf_resume_") as tmp_dl:
            snap_path = snapshot_download(
                repo_id=runs_repo,
                repo_type="dataset",
                token=tok,
                allow_patterns=[f"{remote_subdir}/**"],
                local_dir=tmp_dl,
            )
            src_ckpt = Path(snap_path) / remote_subdir
            if not src_ckpt.is_dir():
                logger.warning("Downloaded snapshot missing expected dir %s", src_ckpt)
                return str(local_ckpt.resolve()) if local_ckpt is not None else None

            dst_ckpt = local_dir / remote_ckpt_name
            if dst_ckpt.exists():
                shutil.rmtree(dst_ckpt)
            shutil.copytree(src_ckpt, dst_ckpt)

        # Restore DifficultyCache if bundled inside the checkpoint
        if difficulty_cache_path:
            ckpt_dc = dst_ckpt / "difficulty_cache.json"
            if ckpt_dc.is_file():
                os.makedirs(os.path.dirname(os.path.abspath(difficulty_cache_path)), exist_ok=True)
                shutil.copy2(ckpt_dc, difficulty_cache_path)
                logger.info("Restored DifficultyCache from %s -> %s", ckpt_dc, difficulty_cache_path)

        # Preserve prior metrics.jsonl on fresh-runtime resume so new rows append instead of overwriting
        if run_log_dir:
            local_metrics = Path(run_log_dir) / "metrics.jsonl"
            if not local_metrics.exists():
                try:
                    remote_metrics = f"{stage_name}/logs/metrics.jsonl"
                    dl_metrics = hf_hub_download(
                        repo_id=runs_repo,
                        filename=remote_metrics,
                        repo_type="dataset",
                        token=tok,
                    )
                    local_metrics.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dl_metrics, local_metrics)
                    logger.info("Restored prior metrics.jsonl from %s/%s -> %s", runs_repo, remote_metrics, local_metrics)
                except Exception:
                    pass

        logger.info("Ready to resume from Hub checkpoint: %s", dst_ckpt)
        return str(dst_ckpt.resolve())

    except Exception as exc:
        logger.warning("maybe_resume_from_hub failed (%s); falling back to local=%s", exc, local_ckpt)
        return str(local_ckpt.resolve()) if local_ckpt is not None else None


class HFCheckpointAndLogCallback(TrainerCallback):
    """
    Disconnect-resilient TrainerCallback:
      - Always logs config.json & metrics.jsonl locally into run_log_dir.
      - When enabled with runs_repo + token, asynchronously uploads checkpoint-<step>/
        (plus DifficultyCache JSON if provided), updates latest_checkpoint.json atomically,
        prunes old remote checkpoints, and periodically syncs logs/TensorBoard.
    """

    def __init__(
        self,
        runs_repo: str = "",
        stage_name: str = "run",
        run_log_dir: str = "",
        token: Optional[str] = None,
        private: bool = False,
        sync_every_n_saves: int = 1,
        sync_logs_interval_steps: int = 20,
        keep_remote_checkpoints: int = 3,
        difficulty_cache_saver: Optional[Callable[[str], None]] = None,
        tb_dir: Optional[str] = None,
        enabled: bool = False,
        extra_config: Optional[Dict[str, Any]] = None,
    ):
        self.runs_repo = (runs_repo or "").strip()
        self.stage_name = (stage_name or "run").strip()
        self.run_log_dir = (run_log_dir or "").strip()
        self.token = _resolve_token(token)
        self.private = bool(private)
        self.sync_every_n_saves = max(1, int(sync_every_n_saves or 1))
        self.sync_logs_interval_steps = max(1, int(sync_logs_interval_steps or 20))
        self.keep_remote_checkpoints = max(1, int(keep_remote_checkpoints or 3))
        self.difficulty_cache_saver = difficulty_cache_saver
        self.tb_dir = tb_dir
        self.extra_config = extra_config or {}

        self.enabled = bool(enabled and self.runs_repo and self.token)
        self._save_count = 0
        self._last_log_sync_step = -1
        self._executor: Optional[ThreadPoolExecutor] = None
        self._futures: List[Future] = []
        self._lock = threading.Lock()
        self._prev_handlers: Dict[int, Any] = {}
        self._closing = False

        if self.enabled:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hf_sync")
            atexit.register(self._flush_quietly)
            self._install_signal_handlers()

    def _install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                prev = signal.getsignal(sig)
                self._prev_handlers[sig] = prev

                def _handler(signum, frame, _prev=prev):
                    if not self._closing:
                        self._closing = True
                        logger.warning("Signal %s received — flushing logs to HF Hub before exit...", signum)
                        try:
                            if self.enabled and self.run_log_dir:
                                sync_logs_to_hub(
                                    runs_repo=self.runs_repo,
                                    stage_name=self.stage_name,
                                    run_log_dir=self.run_log_dir,
                                    tb_dir=self.tb_dir,
                                    token=self.token,
                                    private=self.private,
                                )
                        except Exception:
                            pass
                    if callable(_prev):
                        _prev(signum, frame)
                    elif _prev == signal.SIG_DFL:
                        signal.signal(signum, signal.SIG_DFL)
                        os.kill(os.getpid(), signum)

                signal.signal(sig, _handler)
            except Exception:
                pass

    def _prune_futures(self) -> None:
        with self._lock:
            self._futures = [f for f in self._futures if not f.done()]

    def _has_active_job(self) -> bool:
        self._prune_futures()
        with self._lock:
            return len(self._futures) > 0

    def _submit(self, fn: Callable, *args, **kwargs) -> None:
        if not self.enabled or self._executor is None:
            return
        self._prune_futures()
        fut = self._executor.submit(fn, *args, **kwargs)
        with self._lock:
            self._futures.append(fut)

    def _flush_quietly(self) -> None:
        if self._executor is None:
            return
        try:
            self._executor.shutdown(wait=True, cancel_futures=False)
        except Exception:
            pass
        self._executor = None

    def _upload_checkpoint_worker(self, ckpt_path: Path, step: int) -> None:
        if not ckpt_path.is_dir():
            return
        try:
            api, _ = _get_api(self.token)
            _ensure_repo(api, self.runs_repo, repo_type="dataset", private=self.private)

            remote_ckpt_dir = f"{self.stage_name}/checkpoints/{ckpt_path.name}"
            logger.info("Async uploading %s -> %s/%s ...", ckpt_path, self.runs_repo, remote_ckpt_dir)
            api.upload_folder(
                folder_path=str(ckpt_path),
                path_in_repo=remote_ckpt_dir,
                repo_id=self.runs_repo,
                repo_type="dataset",
                commit_message=f"Checkpoint {ckpt_path.name} ({_utc_now()})",
                ignore_patterns=["*.tmp.*", "__pycache__/*", "*.pyc"],
            )

            pointer_payload = {
                "stage": self.stage_name,
                "checkpoint": ckpt_path.name,
                "step": int(step),
                "updated_utc": _utc_now(),
            }
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                json.dump(pointer_payload, tf, indent=2)
                tmp_ptr = tf.name
            try:
                api.upload_file(
                    path_or_fileobj=tmp_ptr,
                    path_in_repo=f"{self.stage_name}/latest_checkpoint.json",
                    repo_id=self.runs_repo,
                    repo_type="dataset",
                    commit_message=f"Update latest checkpoint -> {ckpt_path.name}",
                )
            finally:
                try:
                    os.remove(tmp_ptr)
                except OSError:
                    pass

            if self.run_log_dir:
                sync_logs_to_hub(
                    runs_repo=self.runs_repo,
                    stage_name=self.stage_name,
                    run_log_dir=self.run_log_dir,
                    tb_dir=self.tb_dir,
                    token=self.token,
                    private=self.private,
                )

            _prune_remote_checkpoints(api, self.runs_repo, self.stage_name, self.keep_remote_checkpoints)
            logger.info("HF Hub checkpoint sync complete: %s (step=%d)", ckpt_path.name, step)
        except Exception as exc:
            logger.warning("Async HF checkpoint upload failed for %s: %s", ckpt_path, exc)

    # ── TrainerCallback hooks ────────────────────────────────────────────────

    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs
    ):
        if not state.is_world_process_zero:
            return
        if not self.tb_dir and args.output_dir:
            self.tb_dir = os.path.join(args.output_dir, "runs")
        if self.run_log_dir:
            log_dir = Path(self.run_log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            cfg_snapshot: Dict[str, Any] = {
                "stage_name": self.stage_name,
                "started_utc": _utc_now(),
                "training_args": _json_safe(args.to_dict() if hasattr(args, "to_dict") else vars(args)),
            }
            if self.extra_config:
                cfg_snapshot["extra"] = _json_safe(self.extra_config)
            try:
                _atomic_write_json(log_dir / "config.json", cfg_snapshot)
            except Exception as exc:
                logger.warning("Failed to write config.json: %s", exc)

    def on_log(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs
    ):
        if not state.is_world_process_zero or not logs:
            return
        if self.run_log_dir:
            log_dir = Path(self.run_log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            rec = {
                "step": int(state.global_step),
                "epoch": float(state.epoch) if state.epoch is not None else None,
                "timestamp_utc": _utc_now(),
            }
            for k, v in logs.items():
                rec[str(k)] = _json_safe(v)
            try:
                with open(log_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception as exc:
                logger.warning("Failed to append metrics.jsonl: %s", exc)

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs
    ):
        if not state.is_world_process_zero or not self.enabled or not self.run_log_dir:
            return
        step = int(state.global_step)
        if step > 0 and step != self._last_log_sync_step and (step % self.sync_logs_interval_steps == 0):
            if not self._has_active_job():
                self._last_log_sync_step = step
                self._submit(
                    sync_logs_to_hub,
                    self.runs_repo,
                    self.stage_name,
                    self.run_log_dir,
                    self.tb_dir,
                    self.token,
                    self.private,
                )

    def on_save(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs
    ):
        if not state.is_world_process_zero:
            return
        self._save_count += 1
        step = int(state.global_step)
        ckpt_dir = Path(args.output_dir) / f"checkpoint-{step}"
        if not ckpt_dir.is_dir():
            ckpt_dir, found_step = _find_latest_local_checkpoint(args.output_dir)
            if ckpt_dir is not None:
                step = found_step

        if ckpt_dir is not None and self.difficulty_cache_saver is not None:
            try:
                self.difficulty_cache_saver(str(ckpt_dir / "difficulty_cache.json"))
            except Exception as exc:
                logger.warning("Failed to save DifficultyCache inside %s: %s", ckpt_dir, exc)

        if self.enabled and ckpt_dir is not None and (self._save_count % self.sync_every_n_saves == 0):
            self._submit(self._upload_checkpoint_worker, ckpt_dir, step)

    def on_train_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs
    ):
        if not state.is_world_process_zero:
            return
        if self.enabled:
            self._flush_quietly()
            if self.run_log_dir:
                sync_logs_to_hub(
                    runs_repo=self.runs_repo,
                    stage_name=self.stage_name,
                    run_log_dir=self.run_log_dir,
                    tb_dir=self.tb_dir,
                    token=self.token,
                    private=self.private,
                )
