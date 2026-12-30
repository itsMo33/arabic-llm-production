from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Read from environment variables, e.g. MODEL_URL=http://model:8000."""

    model_url: str = "http://localhost:8000"
    model_name: str = "arabic-summarizer"
    tokenizer_path: str = ""  # tokenizer.json; without it articles are cut by characters
    max_article_tokens: int = 1024
    max_article_chars: int = 20000
    max_new_tokens: int = 96
    request_timeout_s: float = 60.0
