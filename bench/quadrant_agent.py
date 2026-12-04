"""Harbor adapter: runs quadrant inside each task's container, as the Freehand paper benchmarks its harness.

Build a static binary first (task images range from Alpine to old Debian, so the host build will not run there):
    docker run --rm -v "$PWD":/src -w /src rust:alpine sh -c 'apk add -q musl-dev && cargo build --release --target-dir target/musl'

Then, from the repo root, with Harbor installed (Python 3.12+) and an API key exported:
    harbor run -d <dataset> -a bench.quadrant_agent:QuadrantAgent -m claude-opus-5-5
"""

from __future__ import annotations

import json
import os
import shlex
import tempfile
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

BINARY = Path(os.environ.get("QUADRANT_BIN", Path(__file__).resolve().parents[1] / "target/musl/release/quadrant"))
FORWARD = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY", "OPENAI_BASE_URL",
           "GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_BASE_URL")
ROOT = "/tmp/quadrant"


class QuadrantAgent(BaseAgent):
    SUPPORTS_ATIF = False

    @staticmethod
    def name() -> str:
        return "quadrant"

    def version(self) -> str | None:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        if not BINARY.is_file():
            raise RuntimeError(f"no quadrant binary at {BINARY}: build it (see {__file__}) or set QUADRANT_BIN")
        await environment.exec(f"mkdir -p {ROOT}")
        await environment.upload_file(BINARY, f"{ROOT}/quadrant")
        r = await environment.exec(f"chmod 755 {ROOT}/quadrant && {ROOT}/quadrant --help")
        if r.return_code != 0:
            raise RuntimeError(f"quadrant does not run in this container: {(r.stdout or '')[-500:]}{(r.stderr or '')[-500:]}")

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        with tempfile.TemporaryDirectory() as td:
            task = Path(td) / "task.md"
            task.write_text(instruction, encoding="utf-8")
            task.chmod(0o644)
            await environment.upload_file(task, f"{ROOT}/task.md")
        env = {k: v for k in FORWARD if (v := os.environ.get(k))} | {"QUADRANT_HOME": f"{ROOT}/sessions"}
        model = f"-m {shlex.quote(self.model_name.split('/', 1)[-1])} " if self.model_name else ""
        try:
            await environment.exec(f"{ROOT}/quadrant {model}< {ROOT}/task.md > {ROOT}/reply.txt 2> {ROOT}/stderr.txt", env=env)
        finally:
            r = await environment.exec(f"cat {ROOT}/sessions/*/meta.json")
            if r.return_code == 0 and (r.stdout or "").strip():
                meta = json.loads(r.stdout)
                context.n_input_tokens = meta["usage"]["input"]
                context.n_cache_tokens = meta["usage"]["cached"]
                context.n_output_tokens = meta["usage"]["output"]
                if meta.get("cost") is not None:
                    context.cost_usd = meta["cost"]
                context.metadata = {"harness": "quadrant", "turns": meta["turn"], "elapsed_s": meta["elapsed"]}
            await environment.download_dir(ROOT, self.logs_dir / "quadrant")
