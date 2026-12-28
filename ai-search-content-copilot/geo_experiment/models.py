from __future__ import annotations
import contextlib
import fcntl
import json
import os
import signal
import threading
import time
from pathlib import Path
from brand_study import config as bs_config
from brand_study.ollama_lifecycle import (OllamaAPI, normalize_tag, disk_check_paths,
    free_disk_gb, cli_rm, query_gpus, _sigterm_as_exit)
from geo_experiment import config
from geo_experiment.store import JsonlStore


class ResidencyBlocked(RuntimeError):
    pass


class UnloadNotConfirmed(ResidencyBlocked):
    pass


@contextlib.contextmanager
def _sigterm_ignored():
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    old = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, old)


def loaded_models(api=None):
    api = api or OllamaAPI()
    response = api.session.get(api.base_url + "/api/ps", timeout=api.timeout)
    response.raise_for_status()
    return {normalize_tag(m.get("name") or m.get("model") or "") for m in response.json().get("models", [])}


def part1_lock_live():
    for path in (bs_config.lock_path(), bs_config.llm_dir() / ".llm_label.lock"):
        if not path.exists():
            continue
        try:
            pid = int(json.loads(path.read_text()).get("pid"))
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            continue
        except (OSError, ValueError, TypeError):
            return True
    return False


def unload_and_confirm(api, tag, timeout=60, sleep=time.sleep):
    api.unload(tag)
    deadline = time.monotonic() + timeout
    while True:
        if tag not in loaded_models(api):
            return True
        if time.monotonic() >= deadline:
            return False
        sleep(min(2, max(0, deadline - time.monotonic())))


def release_torch_cuda():
    """Free cached CUDA memory. Clears the cuBLAS workspace (about 8 MB) that stays allocated after the
    encoders are deleted; without this, the next residency gate sees memory_allocated() > 0."""
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear:
        clear()
    torch.cuda.empty_cache()


def residency_gate(next_stage, using=None, api=None, allow_concurrent=False, output_dir=None):
    if part1_lock_live() and not allow_concurrent:
        raise ResidencyBlocked("Part 1 Ollama lock is live")
    api = api or OllamaAPI()
    tags = {normalize_tag(config.GEMMA), normalize_tag(config.QWEN)}
    from geo_experiment.rank import ACTIVE_ENCODERS
    if ACTIVE_ENCODERS:
        raise ResidencyBlocked(f"encoders still loaded: {sorted(ACTIVE_ENCODERS)}")
    release_torch_cuda()
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.memory_allocated() > 0:
            raise ResidencyBlocked("CUDA tensors from an earlier stage are still allocated")
    except ImportError:
        pass
    try:
        loaded = loaded_models(api)
    except Exception as exc:
        raise UnloadNotConfirmed(f"could not query /api/ps before {next_stage}") from exc
    for tag in loaded & (tags - ({normalize_tag(using)} if using else set())):
        try:
            confirmed = unload_and_confirm(api, tag)
        except Exception as exc:
            raise UnloadNotConfirmed(f"could not confirm unload of {tag} before {next_stage}") from exc
        if not confirmed:
            raise UnloadNotConfirmed(f"could not unload {tag} before {next_stage}")
    foreign = sorted(loaded - tags)
    if foreign:
        print(f"Warning: other Ollama models are resident before {next_stage}: {', '.join(foreign)}")
    gpus = query_gpus()
    gpu_free_gb = max((gpu.free_mb for gpu in gpus), default=0) / 1024 if gpus else None
    minimum = 20 if using else 2
    if gpu_free_gb is not None and gpu_free_gb < minimum:
        print(f"Warning: only {gpu_free_gb:.1f} GB GPU memory free before {next_stage}; "
              f"the stage may fall back to CPU or fail to load")
    JsonlStore(Path(output_dir or config.OUTPUT_DIR) / "model_sessions.jsonl").append({"key": f"gate:{next_stage}:{time.time_ns()}",
        "status": "ok", "event": "gate", "stage": next_stage, "using": using,
        "foreign_models": foreign, "gpu_free_gb": gpu_free_gb})


@contextlib.contextmanager
def model_session(tag, api=None, output_dir=None, expected_size_gb=22.0, allow_concurrent=False):
    api = api or OllamaAPI()
    tag = normalize_tag(tag)
    if not tag or tag.startswith("REPLACE_ME"):
        raise ValueError("invalid model tag")
    log = JsonlStore(Path(output_dir or config.OUTPUT_DIR) / "model_sessions.jsonl", ("key",))
    lock_path = Path(output_dir or config.OUTPUT_DIR) / ".ollama.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise ResidencyBlocked("another GEO experiment model session is active") from exc
    owned = in_use = False
    primary = None
    confirmed = None
    try:
        with _sigterm_as_exit():
            try:
                api.version()
                present = tag in api.list_tags()
                if present:
                    in_use = True
                    log.append({"key": f"{tag}:preinstalled:{time.time_ns()}", "tag": tag,
                                "status": "ok", "event": "preinstalled"})
                else:
                    paths = disk_check_paths()
                    if not paths or min(free_disk_gb(p) for p in paths) < expected_size_gb + 10:
                        raise RuntimeError("insufficient or unknown disk space for Ollama pull")
                    owned = True
                    log.append({"key": f"{tag}:pull_start:{time.time_ns()}", "tag": tag,
                                "status": "ok", "event": "pull_start"})
                    api.pull(tag)
                    in_use = True
                    log.append({"key": f"{tag}:pulled:{time.time_ns()}", "tag": tag,
                                "status": "ok", "event": "pulled"})
                yield tag
            except BaseException as exc:
                primary = exc
                raise
            finally:
                with _sigterm_ignored():
                    if in_use:
                        try:
                            confirmed = unload_and_confirm(api, tag)
                        except BaseException:
                            confirmed = False
                    deleted = False
                    if owned:
                        if part1_lock_live():
                            print(f"Part 1 lock live; delete manually when safe: ollama rm {tag}")
                        else:
                            try:
                                api.delete(tag)
                                deleted = tag not in api.list_tags()
                            except BaseException:
                                try:
                                    deleted = tag not in api.list_tags()
                                except BaseException:
                                    deleted = False
                            if not deleted:
                                try:
                                    deleted = bool(cli_rm(tag, api.base_url)) and tag not in api.list_tags()
                                except BaseException:
                                    deleted = False
                            if not deleted:
                                print(f"Could not remove {tag}; when safe, run: ollama rm {tag}")
                    try:
                        log.append({"key": f"{tag}:end:{time.time_ns()}", "tag": tag,
                                    "status": "ok" if primary is None and (not in_use or confirmed is True) else "error",
                                    "event": "session_end" if owned or in_use else "startup_failed", "owned": owned,
                                    "in_use": in_use, "unload_confirmed": confirmed, "deleted": deleted,
                                    "error": repr(primary) if primary else ""})
                    except BaseException:
                        pass
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    if in_use and confirmed is not True and primary is None:
        raise UnloadNotConfirmed(tag)
