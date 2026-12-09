"""Tests for deploy/generate_secrets.py.

_build_redirect_uri and _derive_cookie_secret are pure functions tested in
isolation.  main() is tested by patching Path.home() to a temporary directory
so no real ~/.streamlit/secrets.toml is written during the test run.
"""

# ruff: noqa: S101, S105, S107

import hashlib
import pathlib
import tomllib

import pytest

from deploy.generate_secrets import (
    _GOOGLE_METADATA_URL,
    _HF_METADATA_URL,
    _build_redirect_uri,
    _derive_cookie_secret,
    main,
)

_SPACE_VARS = ("SPACE_HOST", "SPACE_AUTHOR_NAME", "SPACE_REPO_NAME")
_AUTH_VARS = (
    "GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "COOKIE_SECRET",
    "OAUTH_CLIENT_ID", "OAUTH_CLIENT_SECRET",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every auth and Space variable so each test starts from a blank env.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    """
    for var in _AUTH_VARS + _SPACE_VARS:
        monkeypatch.delenv(var, raising=False)


# ---------------------------------------------------------------------------
# _build_redirect_uri
# ---------------------------------------------------------------------------


class TestBuildRedirectUri:
    """_build_redirect_uri constructs the OAuth callback URL from env vars."""

    def test_uses_space_host_when_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """SPACE_HOST → https://<host>/oauth2callback."""
        monkeypatch.setenv("SPACE_HOST", "myuser-myspace.hf.space")
        assert _build_redirect_uri() == (
            "https://myuser-myspace.hf.space/oauth2callback"
        )

    def test_uses_author_and_repo_when_space_host_absent(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """SPACE_AUTHOR_NAME + SPACE_REPO_NAME → correct hf.space URL."""
        monkeypatch.setenv("SPACE_AUTHOR_NAME", "alice")
        monkeypatch.setenv("SPACE_REPO_NAME", "myspace")
        assert _build_redirect_uri() == "https://alice-myspace.hf.space/oauth2callback"

    def test_lowercases_author_and_repo(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Author and repo names are lowercased in the URL."""
        monkeypatch.setenv("SPACE_AUTHOR_NAME", "Alice")
        monkeypatch.setenv("SPACE_REPO_NAME", "MySpace")
        assert _build_redirect_uri() == "https://alice-myspace.hf.space/oauth2callback"

    def test_falls_back_to_localhost_when_no_space_vars(self) -> None:
        """No Space env vars → localhost fallback for local development."""
        assert _build_redirect_uri() == "http://localhost:8501/oauth2callback"


# ---------------------------------------------------------------------------
# _derive_cookie_secret
# ---------------------------------------------------------------------------


class TestDeriveCookieSecret:
    """_derive_cookie_secret returns a stable secret for signing cookies."""

    def test_returns_cookie_secret_env_var_when_set(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """COOKIE_SECRET env var is returned as-is."""
        monkeypatch.setenv("COOKIE_SECRET", "my-explicit-secret")
        assert _derive_cookie_secret("any-client-secret") == "my-explicit-secret"

    def test_derives_from_client_secret_when_env_var_absent(self) -> None:
        """When COOKIE_SECRET is unset, derives secret from the client secret."""
        client_secret = "google-client-secret"
        expected = hashlib.sha256(client_secret.encode()).hexdigest()
        assert _derive_cookie_secret(client_secret) == expected

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


class TestMain:
    """main() writes secrets.toml or exits early when credentials are absent."""

    def _run_main(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: pathlib.Path,
        *,
        client_id: str | None = "test-client-id",
        client_secret: str | None = "test-client-secret",
        hf_credentials: bool = False,
    ) -> pathlib.Path:
        """Set up env and patch Path.home(), then run main().

        Args:
            monkeypatch: Pytest monkeypatch fixture.
            tmp_path: Temporary directory used as the fake home directory.
            client_id: Value for GOOGLE_CLIENT_ID, or None to leave unset.
            client_secret: Value for GOOGLE_CLIENT_SECRET, or None to leave unset.
            hf_credentials: Also set Hugging Face OAuth credentials.

        Returns:
            The path where secrets.toml would be written.

        """
        if client_id is not None:
            monkeypatch.setenv("GOOGLE_CLIENT_ID", client_id)
        if client_secret is not None:
            monkeypatch.setenv("GOOGLE_CLIENT_SECRET", client_secret)
        if hf_credentials:
            monkeypatch.setenv("OAUTH_CLIENT_ID", "hf-id")
            monkeypatch.setenv("OAUTH_CLIENT_SECRET", "hf-secret")

        monkeypatch.setenv("COOKIE_SECRET", "fixed-cookie-secret")
        monkeypatch.setattr(pathlib.Path, "home", lambda: tmp_path)

        main()
        return tmp_path / ".streamlit" / "secrets.toml"

    def test_no_file_written_when_client_id_absent(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
    ) -> None:
        """Missing GOOGLE_CLIENT_ID → secrets.toml is not written."""
        secrets_path = self._run_main(monkeypatch, tmp_path, client_id=None)
        assert not secrets_path.exists()

    def test_no_file_written_when_client_secret_absent(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
    ) -> None:
        """Missing GOOGLE_CLIENT_SECRET → secrets.toml is not written."""
        secrets_path = self._run_main(monkeypatch, tmp_path, client_secret=None)
        assert not secrets_path.exists()


    def test_writes_a_named_section_per_provider(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
    ) -> None:
        """Google and Hugging Face credentials each get an [auth.<name>] table."""
        secrets_path = self._run_main(monkeypatch, tmp_path, hf_credentials=True)
        secrets = tomllib.loads(secrets_path.read_text())
        google = secrets["auth"]["google"]
        assert google["client_id"] == "test-client-id"
        assert google["client_secret"] == "test-client-secret"
        assert google["server_metadata_url"] == _GOOGLE_METADATA_URL
        assert secrets["auth"]["redirect_uri"] == (
            "http://localhost:8501/oauth2callback"
        )
        assert secrets["auth"]["huggingface"]["client_id"] == "hf-id"
        assert secrets["auth"]["huggingface"]["server_metadata_url"] == (
            _HF_METADATA_URL
        )

    def test_hugging_face_alone_is_enough(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
    ) -> None:
        """Without Google credentials, a Hugging Face-only file is written."""
        secrets_path = self._run_main(
            monkeypatch, tmp_path, client_id=None, client_secret=None,
            hf_credentials=True,
        )
        secrets = tomllib.loads(secrets_path.read_text())
        assert set(secrets["auth"]) == {"redirect_uri", "cookie_secret", "huggingface"}

    def test_hugging_face_overrides_the_default_prompt_and_scope(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
    ) -> None:
        """Hugging Face gets an accepted prompt and no email; Google keeps defaults."""
        secrets_path = self._run_main(monkeypatch, tmp_path, hf_credentials=True)
        secrets = tomllib.loads(secrets_path.read_text())
        assert secrets["auth"]["huggingface"]["client_kwargs"] == {
            "prompt": "consent",
            "scope": "openid profile",
        }
        assert "client_kwargs" not in secrets["auth"]["google"]

    def test_quotes_and_backslashes_in_a_secret_stay_valid_toml(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path,
    ) -> None:
        """A secret with TOML string metacharacters round-trips unchanged."""
        tricky = 'a"b\\c'
        secrets_path = self._run_main(monkeypatch, tmp_path, client_secret=tricky)
        secrets = tomllib.loads(secrets_path.read_text())
        assert secrets["auth"]["google"]["client_secret"] == tricky
