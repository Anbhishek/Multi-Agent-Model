from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    qdrant_path: str = "./data/qdrant"
    graph_db_path: str = "./data/knowledge_graph.db"
    memory_db_path: str = "./data/memory.db"
    checkpoint_db_path: str = "./data/checkpoints.db"
    neo4j_uri: str = ""
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    admin_passcode: str = "brain-admin-2026"
    admin_token_secret: str = ""
    daily_pulse_city: str = "Bengaluru"
    daily_pulse_lat: float = 12.9716
    daily_pulse_lon: float = 77.5946
    daily_pulse_news_country: str = "IN"

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def allowed_origins(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    def _resolve_path(self, raw: str, *, is_dir: bool = False) -> Path:
        path = Path(raw)
        if not path.is_absolute():
            path = BACKEND_DIR / path
        if is_dir:
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def resolved_qdrant_path(self) -> Path:
        return self._resolve_path(self.qdrant_path, is_dir=True)

    @property
    def resolved_graph_db_path(self) -> Path:
        return self._resolve_path(self.graph_db_path, is_dir=False)

    @property
    def resolved_memory_db_path(self) -> Path:
        return self._resolve_path(self.memory_db_path, is_dir=False)

    @property
    def resolved_checkpoint_db_path(self) -> Path:
        return self._resolve_path(self.checkpoint_db_path, is_dir=False)


@lru_cache
def get_settings() -> Settings:
    return Settings()
