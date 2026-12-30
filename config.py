"""
AI Scout System — Configuration
Loads all settings from the environment / .env file.
"""

from datetime import date
from pathlib import Path
from typing import Dict, Tuple

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def current_understat_season(today: date | None = None) -> int:
    """Understat labels a season by its starting year (2025 = 2025-26).
    A new season starts in August."""
    today = today or date.today()
    return today.year if today.month >= 8 else today.year - 1


class Settings(BaseSettings):
    """All configuration for the AI Scout system."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # === API keys ===
    GOOGLE_API_KEY: str = ""
    SERPER_API_KEY: str = ""

    # === LLM ===
    GEMINI_MODEL: str = "gemini-2.5-flash"          # reasoning-heavy steps (parse, find, summarise)
    GEMINI_FAST_MODEL: str = "gemini-3.5-flash-lite"  # cheap bulk steps (news sentiment); 2.5-flash-lite is closed to new keys
    # Tried in order for scouting briefs when a model's daily free quota (about 20 requests) is used
    # up: each model has its own quota. Models your key cannot use are skipped.
    GEMINI_BRIEF_FALLBACKS: str = "gemini-3.5-flash-lite,gemini-3.5-flash,gemini-flash-latest,gemini-flash-lite-latest"
    LLM_TIMEOUT_S: float = 60.0
    LLM_MAX_RETRIES: int = 3
    LLM_HANDOVER_TIMEOUT_S: float = 30.0   # with another model to try, don't wait longer than this for one answer
    LLM_CHAIN_BUDGET_S: float = 75.0       # one question, all models together; then the caller's fallback
    # Gemini's free tier allows about 15 requests a minute per model. Calls are paced below that so a
    # run waits a few seconds instead of hitting 429s; 0 turns pacing off.
    LLM_REQUESTS_PER_MINUTE: int = 12
    LLM_MAX_RATE_WAIT_S: float = 65.0   # longest wait honoured when Gemini says "retry in N s"
    LLM_CACHE: bool = True                          # cache structured LLM answers by prompt hash

    # Approximate list prices in USD per million tokens (input, output), used only
    # for the cost estimate printed after a run. Update if Google changes pricing.
    LLM_PRICES_PER_MTOK: Dict[str, Tuple[float, float]] = {
        "gemini-2.5-flash": (0.30, 2.50),
        "gemini-2.5-flash-lite": (0.10, 0.40),
        "gemini-2.5-pro": (1.25, 10.00),
    }

    # === Agent loop ===
    FINDER_MAX_TOOL_STEPS: int = 8      # tool-calling turns per finder attempt
    FINDER_MAX_ATTEMPTS: int = 3        # finder <-> verifier loops
    MIN_VERIFIED_CANDIDATES: int = 5    # verifier sends the finder back below this
    MAX_CANDIDATES: int = 10            # candidates carried into checks and reports
    MIN_MINUTES_FLOOR: int = 600        # smallest league sample a candidate may have, whatever the parser says

    # === Forecast model (v3) ===
    ENABLE_FORECAST: bool = True        # use the fitted model + role search when its artifact exists
    ENABLE_VECTOR_INDEX: bool = True    # ChromaDB style index for role search (numpy fallback)

    # === Concurrency ===
    MAX_CONCURRENCY: int = 5            # simultaneous outbound requests per run

    # === Data sources ===
    UNDERSTAT_SEASON: int = Field(default_factory=current_understat_season)
    UNDERSTAT_FALLBACK_SEASONS: int = 2  # when this season can't be fetched, use the latest cached one this far back
    ENABLE_TRANSFERMARKT: bool = True
    ENABLE_EA_FC: bool = True
    ENABLE_NEWS_SEARCH: bool = True
    HTTP_TIMEOUT_S: float = 20.0
    HTTP_MAX_RETRIES: int = 2
    HTTP_REFUSED_PAUSE_S: float = 600.0   # after a 401/403, skip that host this long (0 = never)

    # === Cache ===
    # Budgets written in pounds or dollars are converted to euros (market values are in euros).
    # Fixed approximations, not live rates; override in .env.
    GBP_TO_EUR: float = 1.17
    USD_TO_EUR: float = 0.92
    CACHE_DIR: str = ".cache"
    CACHE_TTL_HOURS: int = 24

    # === Paths ===
    BASE_DIR: Path = Field(default_factory=lambda: Path(__file__).parent)

    @property
    def cache_path(self) -> Path:
        path = self.BASE_DIR / self.CACHE_DIR
        path.mkdir(parents=True, exist_ok=True)
        return path

    def has_serper(self) -> bool:
        return self.ENABLE_NEWS_SEARCH and bool(self.SERPER_API_KEY)

    def has_gemini(self) -> bool:
        return bool(self.GOOGLE_API_KEY)


# Global settings instance
settings = Settings()


def utf8_console() -> None:
    """Print UTF-8 even where Windows defaults to cp1252 (output piped to a file or another
    program), so the reports' symbols and accented names don't crash the CLI."""
    import sys
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
