"""
vLLM Service Manager - Docker Mode
===================================
Uses 'docker run' to start vllm/vllm-openai:latest instead of subprocess.
Set TERRABOX_USE_DOCKER=true to activate this manager via geo_perception.py imports.

Volume mounts:
  -v ${VLM_MODEL_PATH}:/model:ro    model weights (read-only)
  --shm-size=16g                    shared memory for tensor parallelism

Port mapping:
  -p 9000:8000  (host:container)
  The official vllm-openai image serves on port 8000 internally.

GPU:
  --gpus "device=2,3"  remapped inside container as cuda:0, cuda:1
"""

import subprocess
import time
import os
import requests
import logging
from ..base_manager import BaseServiceManager
from ..resource_allocator import (
    acquire_docker_lease,
    find_reusable_managed_lease,
    is_port_available,
    labels_for_lease,
    record_service_event,
    remove_container_if_exists,
)

logger = logging.getLogger("docker.vllm_manager")


class VLLMDockerManager(BaseServiceManager):
    _instance = None

    HOST = "127.0.0.1"
    PORT = 9000
    API_BASE = f"http://{HOST}:{PORT}/v1"

    # Host path to model directory, mounted as /model inside the container
    MODEL_PATH = os.environ.get("VLM_MODEL_PATH", "")
    # In-container path used as the model identifier in vLLM API requests
    MODEL_NAME = os.environ.get("VLM_MODEL_NAME", "/model")

    CONTAINER_NAME = "terrabox-vllm"
    CONTAINER_BASE = "terrabox-vllm"
    DOCKER_IMAGE = os.environ.get("VLM_DOCKER_IMAGE", "terrabox/vllm:latest")
    GPU_DEVICES = os.environ.get("VLM_GPU_DEVICES", "0")
    TENSOR_PARALLEL_SIZE = os.environ.get("VLM_TENSOR_PARALLEL_SIZE", "1")
    DATA_MOUNT_HOST = os.environ.get("DATA_MOUNT_HOST", "/data1")
    MIN_IMAGE_MODEL_LEN = int(os.environ.get("VLM_MIN_IMAGE_MODEL_LEN", "16384"))
    MAX_MODEL_LEN = MIN_IMAGE_MODEL_LEN
    GPU_MEMORY_UTILIZATION = 0.8
    MIN_FREE_MIB = int(os.environ.get("VLM_MIN_FREE_MIB", "22000"))
    LIMIT_MM_PER_PROMPT = os.environ.get("VLM_LIMIT_MM_PER_PROMPT", "")
    SKIP_MM_PROFILING = os.environ.get("VLM_SKIP_MM_PROFILING", "").strip().lower() in {"1", "true", "yes", "on"}
    MAX_NUM_SEQS = int(os.environ["VLM_MAX_NUM_SEQS"]) if os.environ.get("VLM_MAX_NUM_SEQS") else None
    MAX_NUM_BATCHED_TOKENS = (
        int(os.environ["VLM_MAX_NUM_BATCHED_TOKENS"])
        if os.environ.get("VLM_MAX_NUM_BATCHED_TOKENS")
        else None
    )
    _lease = None

    @classmethod
    def _sync_container_base_for_port(cls):
        """Keep concurrent VLM processes on different pinned ports isolated.

        External-API three-flow rollout runs two perception streams in separate
        Python processes. They can safely share the same service type, but not
        the same fixed container base/name. Otherwise one stream may stop or
        rebuild the other's still-loading VLM container.
        """
        suffix = "" if int(cls.PORT) == 9000 else f"-{int(cls.PORT)}"
        cls.CONTAINER_BASE = f"terrabox-vllm{suffix}"
        if cls._lease is None or not cls.CONTAINER_NAME.startswith(cls.CONTAINER_BASE):
            cls.CONTAINER_NAME = cls.CONTAINER_BASE

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def is_running(cls):
        return cls._is_healthy_on_port(cls.PORT)

    @classmethod
    def _is_healthy_on_port(cls, port: int):
        try:
            resp = requests.get(
                f"http://{cls.HOST}:{port}/health",
                timeout=1,
                proxies={"http": None, "https": None},
            )
            return resp.status_code == 200
        except Exception:
            return False

    @classmethod
    def _container_is_running(cls):
        result = subprocess.run(
            ["docker", "inspect", "--format", "{{.State.Running}}", cls.CONTAINER_NAME],
            capture_output=True, text=True
        )
        return result.returncode == 0 and result.stdout.strip() == "true"

    @classmethod
    def _ensure_image_context_len(cls):
        if int(cls.MAX_MODEL_LEN) < int(cls.MIN_IMAGE_MODEL_LEN):
            logger.warning(
                "vlm_max_model_len=%s is too small for image tasks; using %s.",
                cls.MAX_MODEL_LEN,
                cls.MIN_IMAGE_MODEL_LEN,
            )
            cls.MAX_MODEL_LEN = int(cls.MIN_IMAGE_MODEL_LEN)

    @classmethod
    def _startup_timeout_seconds(cls) -> int:
        try:
            return max(5, int(os.environ.get("TERRABOX_VLM_STARTUP_TIMEOUT_SECONDS", "900")))
        except ValueError:
            return 900

    @classmethod
    def _compatible_adopted_lease(cls):
        return find_reusable_managed_lease(
            service="vlm",
            image=cls.DOCKER_IMAGE,
            container_base=cls.CONTAINER_BASE,
            host=cls.HOST,
            internal_port=8000,
            required_model_path=cls.MODEL_PATH,
            required_cmd_args={
                "--tensor-parallel-size": cls.TENSOR_PARALLEL_SIZE,
                "--max-model-len": str(cls.MAX_MODEL_LEN),
            },
            health_check=cls._is_healthy_on_port,
        )

    @classmethod
    def _adopt_lease(cls, lease) -> None:
        cls._lease = lease
        cls.CONTAINER_NAME = lease.container_name
        cls.PORT = lease.port
        cls.API_BASE = f"http://{cls.HOST}:{cls.PORT}/v1"
        logger.info("Adopted existing vLLM container %s on port %s", lease.container_name, lease.port)

    @classmethod
    def _apply_env_overrides(cls):
        if os.environ.get("VLM_MODEL_PATH"):
            cls.MODEL_PATH = os.environ["VLM_MODEL_PATH"]
        if os.environ.get("VLM_MODEL_NAME"):
            cls.MODEL_NAME = os.environ["VLM_MODEL_NAME"]
        if os.environ.get("VLM_PORT"):
            cls.PORT = int(os.environ["VLM_PORT"])
            cls.API_BASE = f"http://{cls.HOST}:{cls.PORT}/v1"
        if os.environ.get("VLM_GPU_DEVICES"):
            cls.GPU_DEVICES = os.environ["VLM_GPU_DEVICES"]
        if os.environ.get("VLM_TENSOR_PARALLEL_SIZE"):
            cls.TENSOR_PARALLEL_SIZE = str(int(os.environ["VLM_TENSOR_PARALLEL_SIZE"]))
        if os.environ.get("VLM_MAX_MODEL_LEN"):
            cls.MAX_MODEL_LEN = int(os.environ["VLM_MAX_MODEL_LEN"])
            if not os.environ.get("VLM_MIN_IMAGE_MODEL_LEN"):
                cls.MIN_IMAGE_MODEL_LEN = cls.MAX_MODEL_LEN
        if os.environ.get("VLM_MIN_IMAGE_MODEL_LEN"):
            cls.MIN_IMAGE_MODEL_LEN = int(os.environ["VLM_MIN_IMAGE_MODEL_LEN"])
        if os.environ.get("VLM_GPU_MEMORY_UTILIZATION"):
            cls.GPU_MEMORY_UTILIZATION = float(os.environ["VLM_GPU_MEMORY_UTILIZATION"])
        if os.environ.get("VLM_MIN_FREE_MIB"):
            cls.MIN_FREE_MIB = int(os.environ["VLM_MIN_FREE_MIB"])
        if os.environ.get("VLM_LIMIT_MM_PER_PROMPT"):
            cls.LIMIT_MM_PER_PROMPT = os.environ["VLM_LIMIT_MM_PER_PROMPT"]
        if os.environ.get("VLM_SKIP_MM_PROFILING"):
            cls.SKIP_MM_PROFILING = os.environ["VLM_SKIP_MM_PROFILING"].strip().lower() in {"1", "true", "yes", "on"}
        if os.environ.get("VLM_MAX_NUM_SEQS"):
            cls.MAX_NUM_SEQS = int(os.environ["VLM_MAX_NUM_SEQS"])
        if os.environ.get("VLM_MAX_NUM_BATCHED_TOKENS"):
            cls.MAX_NUM_BATCHED_TOKENS = int(os.environ["VLM_MAX_NUM_BATCHED_TOKENS"])
        if os.environ.get("DATA_MOUNT_HOST"):
            cls.DATA_MOUNT_HOST = os.environ["DATA_MOUNT_HOST"]
        cls._sync_container_base_for_port()

    @classmethod
    def _extra_engine_args(cls):
        args = []
        if cls.LIMIT_MM_PER_PROMPT:
            args.extend(["--limit-mm-per-prompt", cls.LIMIT_MM_PER_PROMPT])
        if cls.SKIP_MM_PROFILING:
            args.append("--skip-mm-profiling")
        if cls.MAX_NUM_SEQS is not None:
            args.extend(["--max-num-seqs", str(cls.MAX_NUM_SEQS)])
        if cls.MAX_NUM_BATCHED_TOKENS is not None:
            args.extend(["--max-num-batched-tokens", str(cls.MAX_NUM_BATCHED_TOKENS)])
        return args

    @classmethod
    def _running_container_model_len(cls):
        result = subprocess.run(
            ["docker", "inspect", "--format", "{{json .Config.Cmd}}", cls.CONTAINER_NAME],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            return None

    @classmethod
    def _recover_created_container(cls, *, timeout_seconds: int) -> bool:
        """Start a container that Docker created after its client timed out."""
        try:
            inspected = subprocess.run(
                ["docker", "inspect", cls.CONTAINER_NAME],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if inspected.returncode != 0:
                return False
            started = subprocess.run(
                ["docker", "start", cls.CONTAINER_NAME],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            if started.returncode != 0:
                return False
        except subprocess.TimeoutExpired:
            return False
        record_service_event({
            "event": "start_recovered_after_client_timeout",
            "service": "vlm",
            "container": cls.CONTAINER_NAME,
        })
        logger.warning("Recovered VLM container %s after Docker client timeout.", cls.CONTAINER_NAME)
        return True
        try:
            import json
            cmd = json.loads(result.stdout)
            idx = cmd.index("--max-model-len")
            return int(cmd[idx + 1])
        except Exception:
            return None

    @classmethod
    def _start_docker(cls):
        if cls._container_is_running():
            logger.info(f"Container {cls.CONTAINER_NAME} is running but service is not healthy; rebuilding it.")
            cls.stop_service()

        lease = acquire_docker_lease(
            service="vlm",
            image=cls.DOCKER_IMAGE,
            container_base=cls.CONTAINER_BASE,
            host=cls.HOST,
            base_port=cls.PORT,
            internal_port=8000,
            gpu_count=int(cls.TENSOR_PARALLEL_SIZE),
            min_free_mib=cls.MIN_FREE_MIB,
            fallback_gpu_devices=cls.GPU_DEVICES,
            gpu_env_var="VLM_GPU_DEVICES",
            exclude_manager_cls=cls,
        )
        cls._lease = lease
        cls.CONTAINER_NAME = lease.container_name
        cls.PORT = lease.port
        cls.API_BASE = f"http://{cls.HOST}:{cls.PORT}/v1"
        remove_container_if_exists(cls.CONTAINER_NAME, service="vlm", reason="before_docker_run")

        cmd = [
            "docker", "run", "-d",
            "--name", cls.CONTAINER_NAME,
            *labels_for_lease(lease),
            # Expose only the leased host GPU(s). Relying on `--gpus all` plus
            # CUDA_VISIBLE_DEVICES is not stable across NVIDIA Docker runtime
            # mappings: the process can still see a full container-local device
            # set and warm up on cuda:0, colliding with the agent LLM.
            # This Docker/NVIDIA runtime requires the complete device request
            # to be quoted; without it, create may succeed but start fails
            # with "cannot set both Count and DeviceIDs".
            # Docker's NVIDIA parser requires the quoted device request even
            # when subprocess.run receives argv directly. Without the embedded
            # quotes, `device=2,3` is parsed as Count=3 plus DeviceIDs=[2] and
            # `docker start` fails with "cannot set both Count and DeviceIDs".
            "--gpus", f'"device={lease.gpu_devices}"',
            "-e", "CUDA_VISIBLE_DEVICES=0" if "," not in lease.gpu_devices else (
                "CUDA_VISIBLE_DEVICES=" + ",".join(str(i) for i, _ in enumerate(lease.gpu_devices.split(",")))
            ),
            "-p", f"{lease.port}:{lease.internal_port}",
            "-v", f"{cls.MODEL_PATH}:/model:ro",
            "-v", f"{cls.DATA_MOUNT_HOST}:{cls.DATA_MOUNT_HOST}",
            "--shm-size=16g",
            cls.DOCKER_IMAGE,
            "--model", "/model",
            "--trust-remote-code",
            "--host", "0.0.0.0",
            "--port", "8000",
            "--tensor-parallel-size", cls.TENSOR_PARALLEL_SIZE,
            "--max-model-len", str(cls.MAX_MODEL_LEN),
            "--gpu-memory-utilization", str(cls.GPU_MEMORY_UTILIZATION),
            *cls._extra_engine_args(),
            "--enforce-eager",
            "--allowed-local-media-path", cls.DATA_MOUNT_HOST,
        ]

        logger.info(f"Starting vLLM container (GPU: {lease.gpu_devices}, port: {lease.port}, model: {cls.MODEL_PATH})...")
        record_service_event({"event": "start_requested", "service": "vlm", "lease": lease.__dict__})
        try:
            docker_start_timeout_seconds = max(
                5, int(os.environ.get("TERRABOX_DOCKER_START_TIMEOUT_SECONDS", "90"))
            )
        except ValueError:
            docker_start_timeout_seconds = 90
        # `docker run -d` has intermittently created the VLM container but
        # never returned its client process on this host. `create` + `start`
        # is the same Docker lifecycle with separately bounded operations.
        create_cmd = ["docker", "create", *cmd[3:]]
        stage = "create"
        try:
            result = subprocess.run(
                create_cmd,
                capture_output=True,
                text=True,
                timeout=docker_start_timeout_seconds,
            )
            if result.returncode == 0:
                stage = "start"
                result = subprocess.run(
                    ["docker", "start", cls.CONTAINER_NAME],
                    capture_output=True,
                    text=True,
                    timeout=docker_start_timeout_seconds,
                )
        except subprocess.TimeoutExpired as exc:
            # Model loading happens after Docker starts the container. Do not
            # let a wedged Docker client hold an experiment forever.
            if cls._recover_created_container(timeout_seconds=docker_start_timeout_seconds):
                return
            subprocess.run(
                ["docker", "rm", "-f", cls.CONTAINER_NAME],
                capture_output=True,
                text=True,
                timeout=30,
            )
            record_service_event({
                "event": "start_timeout",
                "service": "vlm",
                "stage": stage,
                "timeout_seconds": docker_start_timeout_seconds,
                "lease": lease.__dict__,
            })
            raise TimeoutError(
                f"docker {stage} for {cls.CONTAINER_NAME} did not return within "
                f"{docker_start_timeout_seconds}s"
            ) from exc
        if result.returncode != 0:
            subprocess.run(["docker", "rm", "-f", cls.CONTAINER_NAME], capture_output=True)
            record_service_event({"event": "start_failed", "service": "vlm", "stderr": result.stderr, "lease": lease.__dict__})
            raise RuntimeError(
                f"Failed to start vLLM container.\nstderr: {result.stderr}"
            )

    @classmethod
    def _get_container_logs(cls, tail: int = 50) -> str:
        result = subprocess.run(
            ["docker", "logs", "--tail", str(tail), cls.CONTAINER_NAME],
            capture_output=True, text=True
        )
        return (result.stdout + result.stderr).strip()

    @classmethod
    def _stop_container_bounded(cls) -> None:
        """Best-effort cleanup that cannot leave an eval blocked on Docker."""
        for command in (
            ["docker", "stop", cls.CONTAINER_NAME],
            ["docker", "rm", "-f", cls.CONTAINER_NAME],
        ):
            try:
                subprocess.run(command, capture_output=True, text=True, timeout=30)
            except subprocess.TimeoutExpired:
                logger.warning(
                    "Timed out running %s for VLM container %s.",
                    " ".join(command[1:]),
                    cls.CONTAINER_NAME,
                )
                record_service_event({
                    "event": "cleanup_timeout",
                    "service": "vlm",
                    "container": cls.CONTAINER_NAME,
                    "command": command[1:],
                })

    @classmethod
    def start_service(cls):
        try:
            from ...agent.config import load_raw_yaml
            d = load_raw_yaml()
            if "vlm_model_path"             in d: cls.MODEL_PATH             = str(d["vlm_model_path"])
            if "vlm_port"                   in d: cls.PORT                   = int(d["vlm_port"]); cls.API_BASE = f"http://{cls.HOST}:{cls.PORT}/v1"
            if "vlm_gpu_devices"            in d: cls.GPU_DEVICES            = str(d["vlm_gpu_devices"])
            if "vlm_tensor_parallel"        in d: cls.TENSOR_PARALLEL_SIZE   = str(int(d["vlm_tensor_parallel"]))
            if "vlm_max_model_len"          in d: cls.MAX_MODEL_LEN          = int(d["vlm_max_model_len"])
            if "vlm_gpu_memory_utilization" in d: cls.GPU_MEMORY_UTILIZATION = float(d["vlm_gpu_memory_utilization"])
            if "docker_data_mount_host"     in d: cls.DATA_MOUNT_HOST        = str(d["docker_data_mount_host"])
        except Exception:
            pass

        cls._apply_env_overrides()
        cls._sync_container_base_for_port()
        cls._ensure_image_context_len()

        if cls.is_running():
            running_len = cls._running_container_model_len()
            if running_len is None or running_len >= cls.MIN_IMAGE_MODEL_LEN:
                return
            logger.warning(
                "Running %s uses --max-model-len %s, below image-safe minimum %s; recreating.",
                cls.CONTAINER_NAME,
                running_len,
                cls.MIN_IMAGE_MODEL_LEN,
            )
            cls.stop_service()

        adopted = cls._compatible_adopted_lease()
        if adopted is not None:
            cls._adopt_lease(adopted)
            return

        # External-API OEA watchers keep one VLM service warm for the GPU lane.
        # During cold load the pinned port can be occupied but not yet healthy;
        # starting a second VLM on the same GPU just OOMs. In warm-service mode,
        # wait for the existing service instead of allocating an alternate port.
        if (
            os.environ.get("TERRABOX_KEEP_VLM_WARM", "").strip().lower()
            in {"1", "true", "yes", "on"}
            and not is_port_available(cls.PORT, cls.HOST)
        ):
            deadline = time.time() + cls._startup_timeout_seconds()
            logger.info(
                "VLM port %s is occupied but not healthy; waiting for warm service before launching another container.",
                cls.PORT,
            )
            while time.time() < deadline:
                adopted = cls._compatible_adopted_lease()
                if adopted is not None:
                    cls._adopt_lease(adopted)
                    return
                if cls.is_running():
                    return
                time.sleep(5)
            raise RuntimeError(
                f"VLM port {cls.PORT} is occupied but no compatible healthy service became ready "
                f"within {cls._startup_timeout_seconds()}s."
            )

        cls._start_docker()

        logger.info("Waiting for vLLM to load model (this may take several minutes)...")
        # Cold-loading a multimodal checkpoint is infrastructure setup, not an
        # inference request.  Callers that prewarm the service can raise this
        # budget without changing normal per-tool request timeouts.
        startup_timeout_seconds = cls._startup_timeout_seconds()
        max_retries = max(1, (startup_timeout_seconds + 4) // 5)
        for i in range(max_retries):
            if cls.is_running():
                logger.info("vLLM service is READY!")
                record_service_event({"event": "ready", "service": "vlm", "lease": cls._lease.__dict__ if cls._lease else None})
                return

            # Mirror the non-Docker manager's process.poll() check:
            # if the container has already exited, stop waiting immediately.
            if not cls._container_is_running():
                logs = cls._get_container_logs()
                raise RuntimeError(
                    f"vLLM container exited unexpectedly.\n"
                    f"--- docker logs (last 50 lines) ---\n{logs}"
                )

            if i % 6 == 0:
                logger.info(f"Still loading... ({i * 5}s elapsed)")

            time.sleep(5)

        cls.stop_service()
        raise TimeoutError("vLLM service failed to start within timeout. Check: docker logs terrabox-vllm")

    @classmethod
    def stop_service(cls):
        logger.info(f"Stopping container {cls.CONTAINER_NAME}...")
        cls._stop_container_bounded()
        record_service_event({"event": "stopped", "service": "vlm", "container": cls.CONTAINER_NAME})


vllm_manager = VLLMDockerManager()
