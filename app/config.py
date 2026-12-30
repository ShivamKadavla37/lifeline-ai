import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env without overriding existing OS / Windows User environment variables
load_dotenv(BASE_DIR / ".env", override=False)

PLACEHOLDER_KEYS = {
    "",
    "your_openrouter_api_key_here",
    "your_cohere_api_key_here",
}


class Settings(BaseSettings):
    """Application configuration loaded from `.env` and OS environment variables."""

    app_name: str = "LifeLine AI"
    environment: str = "development"
    debug: bool = False

    # Database: SQLite works out-of-the-box; swap to MySQL 9.4 anytime:
    # DATABASE_URL=mysql+pymysql://root:PASSWORD@127.0.0.1:3306/lifeline_ai?charset=utf8mb4
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'lifeline.db').as_posix()}"

    # OpenRouter configuration (reads OPENROUTER_API_KEY, falling back to OPENROUTER_KEY_ENV_VAR)
    openrouter_api_key: str = ""
    openrouter_key_env_var: str = "Shivam_API_Key"
    openrouter_model: str = "openrouter/free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_timeout_seconds: float = 30.0

    # Upload limits & session cookie flags
    max_upload_mb: int = 5
    session_cookie_name: str = "lifeline_session"
    cookie_secure: bool = False  # Set COOKIE_SECURE=true in HTTPS production

    allowed_origins: str = "http://127.0.0.1:8000,http://localhost:8000"

    models_dir: Path = BASE_DIR / "models"
    data_dir: Path = BASE_DIR / "data"
    templates_dir: Path = BASE_DIR / "templates"
    static_dir: Path = BASE_DIR / "static"

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def resolved_openrouter_api_key(self) -> str:
        direct_key = self.openrouter_api_key.strip()
        if direct_key and direct_key not in PLACEHOLDER_KEYS:
            return direct_key

        if self.openrouter_key_env_var:
            env_key = (os.getenv(self.openrouter_key_env_var) or "").strip()
            if env_key and env_key not in PLACEHOLDER_KEYS:
                return env_key
        return ""

    @property
    def has_llm_key(self) -> bool:
        return bool(self.resolved_openrouter_api_key)

    @property
    def database_backend(self) -> str:
        url = self.database_url.lower()
        if url.startswith("mysql"):
            return "mysql"
        if url.startswith("postgresql") or url.startswith("postgres"):
            return "postgresql"
        return "sqlite"

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
