"""All hyperparameters live in one YAML file (configs/base.yaml, explained line by line there).
This module loads it into dataclasses and applies command-line overrides such as train.lr=3e-4.
The defaults below match base.yaml; tests/test_model.py checks that both YAML files set every field."""
import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.model import ModelConfig

ROOT = Path(__file__).resolve().parents[1]  # the tiny-gpt/ folder


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    extra_dir: str = "data/extra"
    out_dir: str = "data/processed"
    val_fraction: float = 0.1
    min_docs: int = 10
    seed: int = 1337
    warn_tokens: int = 5_000_000


@dataclass
class TokenizerConfig:
    vocab_size: int = 8000
    character_coverage: float = 0.9995


@dataclass
class TrainConfig:
    out_dir: str = "checkpoints"
    device: str = "auto"
    dtype: str = "auto"
    compile: bool = False
    seed: int = 1337
    micro_batch_size: int = 32
    grad_accum_steps: int = 4
    max_steps: int = 5000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_interval: int = 10
    eval_interval: int = 100
    eval_iters: int = 40
    patience: int = 8
    min_delta: float = 0.001
    sample_tokens: int = 120


@dataclass
class SFTConfig:
    data_dir: str = "data/sft"
    init_from: str = "checkpoints/best.pt"
    out_name: str = "sft"
    n_examples: int = 800
    val_fraction: float = 0.1
    seed: int = 1337
    lr: float = 5e-5
    min_lr: float = 5e-6
    warmup_steps: int = 10
    epochs: int = 3
    batch_size: int = 16
    weight_decay: float = 0.1
    dropout: float = 0.1
    eval_interval: int = 20
    patience: int = 3


@dataclass
class ChatConfig:
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    max_new_tokens: int = 200
    json_temperature: float = 0.2
    json_retries: int = 3


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    chat: ChatConfig = field(default_factory=ChatConfig)


def _coerce(value, default, key):
    """Convert a YAML or command-line value to the type of the field's default.
    (PyYAML reads 6e-4 as a string, and command-line values always arrive as strings.)"""
    kind = type(default)
    try:
        if kind is bool:
            if isinstance(value, bool):
                return value
            text = str(value).strip().lower()
            if text in ("true", "yes", "on", "1"):
                return True
            if text in ("false", "no", "off", "0"):
                return False
            raise ValueError
        if isinstance(value, bool):  # True/False is not a number
            raise ValueError
        if kind is int:
            number = float(value) if isinstance(value, str) else value
            if isinstance(number, float) and not number.is_integer():
                raise ValueError
            return int(number)
        if kind is float:
            return float(value)
        if value is None:
            raise ValueError
        return str(value)
    except (TypeError, ValueError):
        raise SystemExit(f"config value {key}={value!r} should be a {kind.__name__}") from None


def set_value(cfg: Config, dotted_key: str, value) -> None:
    """Set e.g. 'train.lr' to value, refusing keys that don't exist (catches typos)."""
    section_name, _, key = dotted_key.strip().partition(".")
    section = getattr(cfg, section_name, None)
    names = [f.name for f in dataclasses.fields(section)] if dataclasses.is_dataclass(section) else []
    if key not in names:
        valid = ", ".join(names) if names else "sections are " + ", ".join(f.name for f in dataclasses.fields(cfg))
        raise SystemExit(f"unknown config key '{dotted_key}' ({valid})")
    setattr(section, key, _coerce(value, getattr(section, key), dotted_key))


def config_from_dict(data: dict) -> Config:
    cfg = Config()
    for section, values in (data or {}).items():
        if not isinstance(values, dict):
            raise SystemExit(f"config section '{section}' should contain key: value lines")
        for key, value in values.items():
            set_value(cfg, f"{section}.{key}", value)
    return cfg


def load_config(path=None, overrides=()) -> Config:
    """Read a YAML file (relative paths may be relative to tiny-gpt/) and apply 'section.key=value' overrides."""
    data = {}
    if path:
        p = Path(path)
        if not p.is_absolute() and not p.exists():
            p = ROOT / p  # so the scripts work from any folder
        if not p.exists():
            raise SystemExit(f"config file not found: {path}")
        with open(p, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    cfg = config_from_dict(data)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"override '{item}' should look like section.key=value, e.g. train.lr=3e-4")
        set_value(cfg, key, value)
    return cfg


def to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def resolve(path: str) -> Path:
    """Paths in the config are relative to the tiny-gpt/ folder, wherever you run the scripts from."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def cli(description: str, add_arguments=None):
    """Parse --config and 'section.key=value' overrides, plus any extra arguments a script adds."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml", help="YAML config (default: configs/base.yaml)")
    parser.add_argument("overrides", nargs="*", metavar="section.key=value",
                        help="override config values, e.g. train.lr=3e-4 train.max_steps=2000")
    if add_arguments:
        add_arguments(parser)
    args = parser.parse_intermixed_args()
    return load_config(args.config, args.overrides), args
