"""Phase 5.9 automated checks preventing drift across config.py, profiles.py, .env.example, and CI."""

from __future__ import annotations

from pathlib import Path

import yaml

from backend.core.config import Settings
from backend.core.profiles import MODEL_PROFILES


def _parse_env_example(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        assert "=" in line, f"Malformed .env.example line: {raw!r}"
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip()
    return values


def test_env_example_matches_settings_fields_and_defaults() -> None:
    """Verify .env.example documents every Settings field with aligned non-secret defaults."""
    env_path = Path(".env.example")
    assert env_path.exists()
    env_map = _parse_env_example(env_path)
    settings_fields = Settings.model_fields

    missing = sorted(set(settings_fields) - set(env_map))
    extra = sorted(set(env_map) - set(settings_fields))
    assert missing == [], f"Settings fields missing from .env.example: {missing}"
    assert extra == [], f"Deprecated keys in .env.example: {extra}"

    # Verify critical Phase 5.8/5.9 tuned defaults are accurately documented.
    assert env_map["STT_DEVICE"] == settings_fields["STT_DEVICE"].default == "auto"
    assert int(env_map["TTS_ONNX_INTRA_OP_THREADS"]) == settings_fields["TTS_ONNX_INTRA_OP_THREADS"].default == 4
    assert float(env_map["RETRIEVAL_SIMILARITY_THRESHOLD"]) == settings_fields["RETRIEVAL_SIMILARITY_THRESHOLD"].default == 0.45
    assert env_map["MODEL_PROFILE"] == settings_fields["MODEL_PROFILE"].default == "fast"

    # Secrets must remain safe placeholders or empty in version-controlled .env.example.
    assert "REPLACE_WITH" in env_map["JWT_SECRET_KEY"]
    assert env_map["CREDENTIAL_ENCRYPTION_KEY"] == ""


def test_fast_profile_consistency_with_settings_defaults() -> None:
    """Verify default Settings audio/STT/LLM/TTS options align cleanly with Fast Mode profile."""
    fast = MODEL_PROFILES["fast"]
    s = Settings(JWT_SECRET_KEY="x" * 40)
    assert s.MODEL_PROFILE == fast.id
    assert s.STT_MODEL == fast.stt_model
    assert s.STT_BEAM_SIZE == fast.stt_beam_size
    assert s.LLM_MODEL == fast.llm_model
    assert s.TTS_MODEL == fast.tts_model
    assert s.TTS_RUNTIME == fast.tts_runtime


def test_github_actions_ci_uses_requirements_ruff_alembic_and_offline_guards() -> None:
    """Verify CI YAML syntax, least-privilege permissions, requirements sync, and full test/lint scope."""
    ci_path = Path(".github/workflows/ci.yml")
    assert ci_path.exists()
    data = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert data.get("permissions", {}).get("contents") == "read"

    steps = data["jobs"]["lint-migrate-and-test"]["steps"]
    combined_runs = "\n".join(str(step.get("run", "")) for step in steps)
    assert "requirements.txt" in combined_runs
    assert "pip check" in combined_runs
    assert "ruff check backend engine alembic tests load_tests experiments" in combined_runs
    assert "command.upgrade(cfg, 'head')" in combined_runs
    assert "pytest tests -v" in combined_runs

    # Platform markers keep Windows-only packages out of Linux CPU CI while retaining exact pins.
    reqs = Path("requirements.txt").read_text(encoding="utf-8")
    assert 'pywin32==312; sys_platform == "win32"' in reqs
    assert 'win32_setctime==1.2.1; sys_platform == "win32"' in reqs
