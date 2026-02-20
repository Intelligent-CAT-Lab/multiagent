# config/config_loader.py
"""
Configuration loader for PLAgent.
Supports YAML-based configuration similar to SWE-agent.
"""
from __future__ import annotations
import os
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ModelConfig:
    """Configuration for LLM models."""
    name: str = "claude-sonnet-4-20250514"
    provider: str = "anthropic"
    temperature: float = 0.0
    max_tokens: int = 4096

    # Cost tracking
    input_cost_per_1m: float = 3.00
    output_cost_per_1m: float = 15.00

    def get_full_name(self) -> str:
        """Get full model name with provider prefix."""
        if self.provider and not self.name.startswith(f"{self.provider}:"):
            return f"{self.provider}:{self.name}"
        return self.name


@dataclass
class AgentConfig:
    """Configuration for individual agents."""
    temperature: float = 0.0
    enabled: bool = True

    # Agent-specific settings
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PlannerConfig(AgentConfig):
    """Configuration for the Planner agent (self-planning mode)."""
    temperature: float = 0.8  # Higher temperature for diverse plans
    max_refinements: int = 2


@dataclass
class LocalizerConfig(AgentConfig):
    """Configuration for the Localizer agent."""
    skip_on_high_feasibility: bool = True
    feasibility_threshold: float = 0.7


@dataclass
class ReproducerConfig(AgentConfig):
    """Configuration for the Reproducer agent."""
    temperature: float = 0.3  # Lower temperature for precise scripts
    run_regression_tests: bool = True
    regression_tests_file: str = "regression_tests/tests.json"


@dataclass
class PatchEditorConfig(AgentConfig):
    """Configuration for the Patch Editor agent."""
    generate_unified_diff: bool = True


@dataclass
class DockerConfig:
    """Configuration for Docker execution."""
    timeout: int = 600
    image_prefix: str = "swebench"
    use_shared_container: bool = True
    cleanup_on_exit: bool = True


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    log_dir: str = "logs"
    save_jsonl: bool = True
    save_text: bool = True
    track_costs: bool = True
    verbose: bool = False


@dataclass
class PLAgentConfig:
    """Main configuration for PLAgent."""
    # Cost limits
    max_cost_per_instance: float = 2.0  # Maximum cost in USD per instance

    # Model configuration
    model: ModelConfig = field(default_factory=ModelConfig)

    # Agent configurations
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    localizer: LocalizerConfig = field(default_factory=LocalizerConfig)
    reproducer: ReproducerConfig = field(default_factory=ReproducerConfig)
    patch_editor: PatchEditorConfig = field(default_factory=PatchEditorConfig)

    # Docker configuration
    docker: DockerConfig = field(default_factory=DockerConfig)

    # Logging configuration
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # Instance configuration
    instances_type: str = "swe_bench"  # swe_bench or file
    instances_subset: str = "lite"  # lite, verified, full
    instances_split: str = "dev"  # dev or test

    # Output configuration
    output_dir: str = "trajectories"
    save_predictions: bool = True
    save_trajectory: bool = True

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PLAgentConfig':
        """Create config from dictionary."""
        config = cls()

        # Cost limits
        config.max_cost_per_instance = data.get('max_cost_per_instance', config.max_cost_per_instance)

        # Model config
        if 'model' in data:
            model_data = data['model']
            config.model = ModelConfig(
                name=model_data.get('name', config.model.name),
                provider=model_data.get('provider', config.model.provider),
                temperature=model_data.get('temperature', config.model.temperature),
                max_tokens=model_data.get('max_tokens', config.model.max_tokens),
                input_cost_per_1m=model_data.get('input_cost_per_1m', config.model.input_cost_per_1m),
                output_cost_per_1m=model_data.get('output_cost_per_1m', config.model.output_cost_per_1m),
            )

        # Agent configs
        if 'planner' in data:
            planner_data = data['planner']
            config.planner = PlannerConfig(
                temperature=planner_data.get('temperature', config.planner.temperature),
                enabled=planner_data.get('enabled', config.planner.enabled),
                max_refinements=planner_data.get('max_refinements', config.planner.max_refinements),
            )

        if 'localizer' in data:
            loc_data = data['localizer']
            config.localizer = LocalizerConfig(
                temperature=loc_data.get('temperature', config.localizer.temperature),
                enabled=loc_data.get('enabled', config.localizer.enabled),
                skip_on_high_feasibility=loc_data.get('skip_on_high_feasibility', config.localizer.skip_on_high_feasibility),
                feasibility_threshold=loc_data.get('feasibility_threshold', config.localizer.feasibility_threshold),
            )

        if 'reproducer' in data:
            rep_data = data['reproducer']
            config.reproducer = ReproducerConfig(
                temperature=rep_data.get('temperature', config.reproducer.temperature),
                enabled=rep_data.get('enabled', config.reproducer.enabled),
                run_regression_tests=rep_data.get('run_regression_tests', config.reproducer.run_regression_tests),
                regression_tests_file=rep_data.get('regression_tests_file', config.reproducer.regression_tests_file),
            )

        if 'patch_editor' in data:
            pe_data = data['patch_editor']
            config.patch_editor = PatchEditorConfig(
                temperature=pe_data.get('temperature', config.patch_editor.temperature),
                enabled=pe_data.get('enabled', config.patch_editor.enabled),
                generate_unified_diff=pe_data.get('generate_unified_diff', config.patch_editor.generate_unified_diff),
            )

        # Docker config
        if 'docker' in data:
            docker_data = data['docker']
            config.docker = DockerConfig(
                timeout=docker_data.get('timeout', config.docker.timeout),
                image_prefix=docker_data.get('image_prefix', config.docker.image_prefix),
                use_shared_container=docker_data.get('use_shared_container', config.docker.use_shared_container),
                cleanup_on_exit=docker_data.get('cleanup_on_exit', config.docker.cleanup_on_exit),
            )

        # Logging config
        if 'logging' in data:
            log_data = data['logging']
            config.logging = LoggingConfig(
                log_dir=log_data.get('log_dir', config.logging.log_dir),
                save_jsonl=log_data.get('save_jsonl', config.logging.save_jsonl),
                save_text=log_data.get('save_text', config.logging.save_text),
                track_costs=log_data.get('track_costs', config.logging.track_costs),
                verbose=log_data.get('verbose', config.logging.verbose),
            )

        # Instance config
        config.instances_type = data.get('instances_type', config.instances_type)
        config.instances_subset = data.get('instances_subset', config.instances_subset)
        config.instances_split = data.get('instances_split', config.instances_split)

        # Output config
        config.output_dir = data.get('output_dir', config.output_dir)
        config.save_predictions = data.get('save_predictions', config.save_predictions)
        config.save_trajectory = data.get('save_trajectory', config.save_trajectory)

        return config

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'max_cost_per_instance': self.max_cost_per_instance,
            'model': {
                'name': self.model.name,
                'provider': self.model.provider,
                'temperature': self.model.temperature,
                'max_tokens': self.model.max_tokens,
                'input_cost_per_1m': self.model.input_cost_per_1m,
                'output_cost_per_1m': self.model.output_cost_per_1m,
            },
            'planner': {
                'temperature': self.planner.temperature,
                'enabled': self.planner.enabled,
                'max_refinements': self.planner.max_refinements,
            },
            'localizer': {
                'temperature': self.localizer.temperature,
                'enabled': self.localizer.enabled,
                'skip_on_high_feasibility': self.localizer.skip_on_high_feasibility,
                'feasibility_threshold': self.localizer.feasibility_threshold,
            },
            'reproducer': {
                'temperature': self.reproducer.temperature,
                'enabled': self.reproducer.enabled,
                'run_regression_tests': self.reproducer.run_regression_tests,
                'regression_tests_file': self.reproducer.regression_tests_file,
            },
            'patch_editor': {
                'temperature': self.patch_editor.temperature,
                'enabled': self.patch_editor.enabled,
                'generate_unified_diff': self.patch_editor.generate_unified_diff,
            },
            'docker': {
                'timeout': self.docker.timeout,
                'image_prefix': self.docker.image_prefix,
                'use_shared_container': self.docker.use_shared_container,
                'cleanup_on_exit': self.docker.cleanup_on_exit,
            },
            'logging': {
                'log_dir': self.logging.log_dir,
                'save_jsonl': self.logging.save_jsonl,
                'save_text': self.logging.save_text,
                'track_costs': self.logging.track_costs,
                'verbose': self.logging.verbose,
            },
            'instances_type': self.instances_type,
            'instances_subset': self.instances_subset,
            'instances_split': self.instances_split,
            'output_dir': self.output_dir,
            'save_predictions': self.save_predictions,
            'save_trajectory': self.save_trajectory,
        }


def load_config(config_path: str) -> PLAgentConfig:
    """
    Load configuration from a YAML file.

    Args:
        config_path: Path to YAML config file

    Returns:
        PLAgentConfig object
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, 'r') as f:
        data = yaml.safe_load(f)

    return PLAgentConfig.from_dict(data or {})


def get_default_config() -> PLAgentConfig:
    """Get the default configuration."""
    return PLAgentConfig()


def save_config(config: PLAgentConfig, config_path: str):
    """
    Save configuration to a YAML file.

    Args:
        config: PLAgentConfig object
        config_path: Path to save YAML config
    """
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False, sort_keys=False)
