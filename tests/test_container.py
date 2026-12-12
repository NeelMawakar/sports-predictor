"""Static checks on the container files. They cannot build the image (CI would
need a Docker step for that) but catch the mistakes that break it silently."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text()
ENTRYPOINT = ROOT / "docker" / "entrypoint.sh"


def ignored(name: str) -> bool:
    lines = (ROOT / ".dockerignore").read_text().split()
    return name in lines


def copied_sources() -> list[str]:
    sources = []
    for line in DOCKERFILE.splitlines():
        match = re.match(r"COPY\s+(?:--from=\S+\s+)?(\S+(?:\s+\S+)*)\s+\S+$", line)
        if match and "--from" not in line:
            sources += match.group(1).split()
    return sources


def test_copied_files_exist_and_are_not_ignored():
    sources = copied_sources()
    assert sources
    for source in sources:
        assert (ROOT / source.rstrip("/")).exists(), source
        assert not ignored(source.rstrip("/")), source


def test_data_and_secrets_stay_out_of_the_image_context():
    for name in ("data", "models", ".git", ".venv"):
        assert ignored(name)


def test_default_paths_line_up():
    # The server reads ../data/predictor.db and ../web/dist relative to server/,
    # and the pipeline writes data/predictor.db relative to its working directory.
    assert "WORKDIR /app\n" in DOCKERFILE
    assert "/app/server/dist" in DOCKERFILE and "/app/web/dist" in DOCKERFILE
    assert "VOLUME /app/data" in DOCKERFILE
    assert "db=data/predictor.db" in ENTRYPOINT.read_text()
    assert "cd /app" in ENTRYPOINT.read_text()


def test_runs_as_non_root_and_listens_on_all_interfaces():
    assert re.search(r"^USER app$", DOCKERFILE, re.M)
    assert "HOST=0.0.0.0" in DOCKERFILE
    assert "EXPOSE 4000" in DOCKERFILE


def test_node_version_matches_package_engines():
    engines = (ROOT / "server" / "package.json").read_text()
    assert '"node": ">=24' in engines
    assert "node:24" in DOCKERFILE


def test_entrypoint_is_valid_shell_and_builds_only_when_missing():
    subprocess.run(["sh", "-n", str(ENTRYPOINT)], check=True)
    text = ENTRYPOINT.read_text()
    assert text.startswith("#!/bin/sh")
    serve = text.split("serve)")[1].split(";;")[0]
    assert '[ ! -f "$db" ]' in serve
    assert "predictor build" in serve
    assert serve.rstrip().endswith("exec node server/dist/index.js")


def test_dockerfile_makes_the_entrypoint_executable():
    # The checked-in file mode does not matter: the Dockerfile sets it.
    assert "chmod +x /usr/local/bin/entrypoint.sh" in DOCKERFILE


def test_volume_is_chowned_before_dropping_privileges():
    assert DOCKERFILE.index("chown app /app/data") < DOCKERFILE.index("USER app")


def test_healthcheck_uses_health_endpoint_and_port():
    assert "/api/health" in DOCKERFILE and "process.env.PORT" in DOCKERFILE


def test_entrypoint_forwards_signals_and_checks_the_volume_is_writable():
    text = ENTRYPOINT.read_text()
    assert "trap" in text and "TERM" in text
    assert "[ -w data ]" in text


def test_server_stops_on_sigterm():
    assert "SIGTERM" in (ROOT / "server" / "src" / "index.ts").read_text()
