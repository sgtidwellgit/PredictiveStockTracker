from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    db_host: str = "10.0.0.200"
    db_port: int = 5432
    db_name: str = "stocks"
    db_user: str = "stockuser"
    db_password: str = ""

    alpha_vantage_api_key: str = ""
    polygon_api_key: str = ""

    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "StockTracker/1.0"
    news_api_key: str = ""

    etrade_consumer_key: str = ""
    etrade_consumer_secret: str = ""
    etrade_sandbox: bool = True

    fred_api_key: str = ""

    fmp_api_key: str = ""

    llm_model_path: str = r"D:\languagemodels\base_models\QwenQwen2.5-7B-Instruct"

    host: str = "127.0.0.1"
    port: int = 8000

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+psycopg2://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    class Config:
        env_file = ".env"


settings = Settings()
