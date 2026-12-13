"""Typed access to ``configs/data.yaml``.

All scientific constants (cutoff, thresholds, floor) live in the YAML file so that
experiments can change them without touching code, and so every value is cited in one place.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data.yaml"


class PathsConfig(BaseModel):
    raw_dir: Path
    processed_dir: Path
    model_ready_dir: Path
    external_dir: Path
    research_dir: Path


class EsaKelvinsConfig(BaseModel):
    zenodo_record: int
    doi: str
    license: str
    url: str
    archive_name: str
    archive_md5: str = Field(pattern=r"^[0-9a-f]{32}$")
    archive_bytes: int
    raw_subdir: str
    extracted_root: str
    files: dict[str, str]
    nested_zips: list[str] = []


class ProblemConfig(BaseModel):
    cutoff_days: float = Field(gt=0)
    final_cdm_max_time_to_tca_days: float = Field(gt=0)
    high_risk_log10_threshold: float
    risk_floor_log10: float
    competition_clip_value: float


class SpaceWeatherConfig(BaseModel):
    url: str
    subdir: str
    file: str


class DatingConfig(BaseModel):
    window_start: str
    window_end: str
    f10_tolerance: float = Field(ge=0)
    min_score: float = Field(gt=0, le=1)
    max_tca_span_days: int = Field(ge=0)


class FeaturesConfig(BaseModel):
    diluted_mahalanobis_threshold: float = Field(gt=0)


class ChaserGroupTolerance(BaseModel):
    sma_km: float = Field(ge=0)
    inc_deg: float = Field(ge=0)
    ecc: float = Field(ge=0)


class SplitsConfig(BaseModel):
    seed: int
    s2_n_folds: int = Field(ge=2)
    s2_n_repeats: int = Field(ge=1)
    s3_n_folds: int = Field(ge=2)
    s4_test_years: list[int]
    s4_embargo_days: int = Field(ge=0)
    chaser_group_tolerance: ChaserGroupTolerance


class DataConfig(BaseModel):
    paths: PathsConfig
    esa_kelvins: EsaKelvinsConfig
    problem: ProblemConfig
    space_weather: SpaceWeatherConfig
    dating: DatingConfig
    features: FeaturesConfig
    splits: SplitsConfig

    @property
    def space_weather_file(self) -> Path:
        return self.resolve(self.paths.external_dir) / self.space_weather.subdir / self.space_weather.file

    @property
    def model_ready_dir(self) -> Path:
        return self.resolve(self.paths.model_ready_dir) / "esa"

    def resolve(self, p: Path | str) -> Path:
        """Resolve a repo-relative path to an absolute path."""
        p = Path(p)
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def esa_raw_dir(self) -> Path:
        return self.resolve(self.paths.raw_dir) / self.esa_kelvins.raw_subdir

    @property
    def esa_extracted_root(self) -> Path:
        return self.esa_raw_dir / self.esa_kelvins.extracted_root

    @property
    def esa_processed_dir(self) -> Path:
        return self.resolve(self.paths.processed_dir) / "esa"

    def esa_file(self, logical_name: str) -> Path:
        return self.esa_extracted_root / self.esa_kelvins.files[logical_name]


@lru_cache(maxsize=4)
def load_config(path: Path | str = DEFAULT_CONFIG) -> DataConfig:
    with open(path, encoding="utf-8") as fh:
        return DataConfig.model_validate(yaml.safe_load(fh))
