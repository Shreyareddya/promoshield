import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent

class ProjectSettings(BaseModel):
    name: str = "PromoShield"
    version: str = "1.0.0"
    description: str = "Agentic AI Platform for Promotion Abuse Detection"
    seed: int = 42

class PathsSettings(BaseModel):
    raw_zip: Path = PROJECT_ROOT / "rasje-osfstorage-archive.zip"
    data_dir: Path = PROJECT_ROOT / "data"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    features_dir: Path = PROJECT_ROOT / "data" / "features"
    fixtures_dir: Path = PROJECT_ROOT / "data" / "fixtures"
    models_dir: Path = PROJECT_ROOT / "models"
    reports_dir: Path = PROJECT_ROOT / "reports"
    dashboard_data_dir: Path = PROJECT_ROOT / "promo_dashboard" / "data"

class SplitSettings(BaseModel):
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    stratify: bool = True
    random_state: int = 42

class LeakageSettings(BaseModel):
    target_encoding_strategy: str = "k_fold_out_of_fold"
    num_folds: int = 5
    smoothing_prior_alpha: float = 10.0
    mask_eval_labels: bool = True

class GraphSettings(BaseModel):
    relations: List[str] = ["r1", "r3", "r6", "r7", "r8"]
    max_group_size: int = 10
    prune_strategy: str = "relation_types_ge_2_or_weight_ge_3"
    louvain_resolution: float = 1.0
    louvain_random_state: int = 42

class ModelsSettings(BaseModel):
    baseline_models: List[str] = ["logistic_regression", "random_forest", "xgboost"]
    advanced_models: List[str] = ["lightgbm", "catboost", "xgboost_optuna", "graphsage"]
    calibration_method: str = "isotonic"
    operating_threshold: float = 0.50

class AgentsSettings(BaseModel):
    default_model: str = "gemini-2.5-flash"
    temperature: float = 0.1
    max_supervisor_steps: int = 5
    retry_attempts: int = 5
    backoff_factor: float = 1.5
    cache_ttl_seconds: int = 3600
    enable_critic_guardrail: bool = True
    min_groundedness_threshold: float = 0.98

class ApiSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    enable_sse_streaming: bool = True

class Settings(BaseSettings):
    project: ProjectSettings = ProjectSettings()
    paths: PathsSettings = PathsSettings()
    split: SplitSettings = SplitSettings()
    leakage: LeakageSettings = LeakageSettings()
    graph: GraphSettings = GraphSettings()
    models: ModelsSettings = ModelsSettings()
    agents: AgentsSettings = AgentsSettings()
    api: ApiSettings = ApiSettings()

    # Direct Env Overrides
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    seed: int = Field(default=42, alias="SEED")
    duckdb_memory_limit: str = Field(default="4GB", alias="DUCKDB_MEMORY_LIMIT")
    environment: str = Field(default="development", alias="ENVIRONMENT")

    class Config:
        env_file = ".env"
        extra = "ignore"

def load_settings(config_path: Optional[str] = None) -> Settings:
    yaml_config: Dict[str, Any] = {}
    cfg_file = Path(config_path) if config_path else (PROJECT_ROOT / "config" / "default_config.yaml")
    
    if cfg_file.exists():
        with open(cfg_file, "r") as f:
            yaml_config = yaml.safe_load(f) or {}

    settings = Settings()
    if "project" in yaml_config:
        settings.project = ProjectSettings(**yaml_config["project"])
    if "split" in yaml_config:
        settings.split = SplitSettings(**yaml_config["split"])
    if "leakage_safeguards" in yaml_config:
        settings.leakage = LeakageSettings(**yaml_config["leakage_safeguards"])
    if "graph" in yaml_config:
        settings.graph = GraphSettings(**yaml_config["graph"])
    if "models" in yaml_config:
        settings.models = ModelsSettings(**yaml_config["models"])
    if "agents" in yaml_config:
        settings.agents = AgentsSettings(**yaml_config["agents"])
    if "api" in yaml_config:
        settings.api = ApiSettings(**yaml_config["api"])
    
    return settings

settings = load_settings()
