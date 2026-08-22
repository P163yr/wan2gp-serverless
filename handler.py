"""
RunPod Serverless handler for Wan2GP.

Reuses Wan2GP's own in-process MCP server (shared/mcp_server.py) instead of
reimplementing generate_media()'s 50+ argument call convention. This mirrors
exactly how Wan2GP's own "Deepy Prime" feature talks to itself
(shared/deepy/prime_tools.py) - a persistent in-process MCP client wrapping
a single "wangp" server, kept alive across requests on a warm worker.
"""

import os
import sys
import json
import time
import logging
from pathlib import Path
from contextlib import AsyncExitStack

import anyio
from anyio.from_thread import start_blocking_portal

import runpod

# ---------------------------------------------------------------------------
# Locate the Wan2GP repo root. On your Pod it's /workspace/Wan2GP because the
# network volume is mounted at /workspace. On a Serverless worker the SAME
# volume will be mounted at /runpod-volume instead - so we check both.
# Override with the WANGP_ROOT env var on the endpoint if neither matches.
# ---------------------------------------------------------------------------
_CANDIDATE_ROOTS = [
    os.environ.get("WANGP_ROOT"),
    "/runpod-volume/Wan2GP",
    "/workspace/Wan2GP",
]
WANGP_ROOT = next((p for p in _CANDIDATE_ROOTS if p and Path(p).exists()), None)
if WANGP_ROOT is None:
    raise RuntimeError(
        "Could not locate Wan2GP root. Checked: "
        f"{_CANDIDATE_ROOTS}. Set WANGP_ROOT env var explicitly on the endpoint."
    )

sys.path.insert(0, WANGP_ROOT)
os.chdir(WANGP_ROOT)

from shared.api import init as wangp_init          # noqa: E402
from shared.mcp_server import build_inprocess_server  # noqa: E402

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("wangp-handler")


class WangpWorker:
    """
    Keeps one WanGPSession + one in-process MCP client alive for the
    lifetime of the serverless worker process, so warm invocations reuse
    already-loaded models instead of reinitializing every request.
    """

    def __init__(self):
        log.info("Cold start: initializing WanGPSession from %s", WANGP_ROOT)
        self.session = wangp_init(
            root=WANGP_ROOT,
            config_path=os.path.join(WANGP_ROOT, "wgp_config.json"),
            output_dir=os.environ.get("WANGP_OUTPUT_DIR", os.path.join(WANGP_ROOT, "outputs")),
            console_output=False,
            console_isatty=False,
        )
        self._server = build_inprocess_server(self.session, default_job_event_limit=0)

        self._portal_ctx = start_blocking_portal(name="wangp-serverless")
        self._portal = self._portal_ctx.__enter__()
        self._client = None
        self._exit_stack = None
        self._portal.call(self._connect)
        log.info("WanGP MCP client ready.")

    async def _connect(self):
        from mcp.shared.memory import create_connected_server_and_client_session

        self._exit_stack = AsyncExitStack()
        await self._exit_stack.__aenter__()
        self._client = await self._exit_stack.enter_async_context(
            create_connected_server_and_client_session(self._server._mcp_server)
        )
        await self._client.initialize()

    def call_tool_sync(self, name: str, arguments: dict, timeout: float = 1800.0):
        async def _call():
            return await self._client.call_tool(name, arguments)

        return self._portal.call(_call)

    def shutdown(self):
        if self._exit_stack is not None:
            self._portal.call(self._exit_stack.__aexit__, None, None, None)
        self._portal_ctx.__exit__(None, None, None)


# One worker instance per container. Cold on first request, warm after.
_worker = WangpWorker()


def _extract_tool_result(mcp_result):
    """
    mcp call_tool() returns a CallToolResult with .content (list of content
    blocks) and often .structuredContent / .isError. Wan2GP's tools return
    JSON-able dicts, so try structuredContent first, else parse the first
    text block.
    """
    if getattr(mcp_result, "isError", False):
        text = "".join(getattr(b, "text", "") for b in mcp_result.content)
        raise RuntimeError(f"WanGP tool error: {text}")

    structured = getattr(mcp_result, "structuredContent", None)
    if structured is not None:
        return structured

    for block in mcp_result.content:
        text = getattr(block, "text", None)
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"raw_text": text}
    return None


def handler(job):
    """
    Expected job["input"] shape - confirmed working against minimax_h3_fl2va:
    {
      "settings": {
        "model_type": "minimax_h3_fl2va",
        "prompt": "integrated_multimodal_description: [Shot 1] ...\n"
                   "overall_soundscape: ...\n"
                   "non_diegetic_music: N/A",
        "resolution": "832x480",
        "video_length": 107,
        "num_inference_steps": 20,
        "seed": 42,
        "sample_solver": "euler",
        "flow_shift": 12.0
      },
      "wait_timeout_s": 1800          # optional
    }

    For other WanGP models, call wangp_get_default_settings / wangp_get_model_schema
    for that model_type first - field names and prompt format vary per family.
    """
    inp = job.get("input", {})
    settings = inp.get("settings")
    if not settings:
        return {"error": "job.input.settings is required (a WanGP generation settings dict)"}

    timeout_s = float(inp.get("wait_timeout_s", 1800))

    try:
        result = _worker.call_tool_sync(
            "wangp_generate",
            {"source": settings, "wait": True, "timeout_s": timeout_s},
        )
        snapshot = _extract_tool_result(result)
    except Exception as e:
        log.exception("Generation failed")
        return {"error": str(e)}

    # Confirmed shape from a real run (minimax_h3_fl2va, 107 frames, 20 steps):
    # snapshot["result"] = {
    #   "success": true, "generated_files": ["/abs/path/to/video.mp4"],
    #   "gallery_items": [{"gallery_id": ..., "path": "/abs/path/...", "media_type": "video", ...}]
    # }
    # No separate gallery lookup needed - the path is right here.
    job_result = (snapshot or {}).get("result", {})
    if not job_result.get("success"):
        return {"error": "Generation did not succeed", "job_snapshot": snapshot}

    generated_files = job_result.get("generated_files", [])
    if not generated_files:
        return {"error": "No output files produced", "job_snapshot": snapshot}

    output_path = generated_files[0]

    # Serverless handlers can't just return a local filesystem path - the
    # caller has no access to this container. Upload it somewhere reachable.
    # Swap in your own uploader; a minimal S3-compatible example:
    #
    #   import boto3
    #   s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT_URL"])
    #   key = os.path.basename(output_path)
    #   s3.upload_file(output_path, os.environ["S3_BUCKET"], key)
    #   video_url = f"{os.environ['S3_PUBLIC_BASE_URL']}/{key}"
    #
    # Until that's wired up, we return the in-container path plus metadata
    # so you can confirm generation works before adding upload plumbing.
    return {
        "output_path": output_path,
        "generated_files": generated_files,
        "generation_time_s": job_result.get("generation_time"),
        "job_id": snapshot.get("job_id"),
    }


runpod.serverless.start({"handler": handler})
