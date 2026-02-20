"""
PLAgent - Main entry point for running SWE-bench instances.

Supports both single instance execution and loading from various sources:
- Local JSONL files (--jsonl)
- HuggingFace SWE-bench datasets (--swe-bench)

Examples:
    # Run from local JSONL file (original interface)
    python main.py --jsonl data.jsonl --instance astropy__astropy-13033

    # Run from SWE-bench Lite
    python main.py --swe-bench lite --instance astropy__astropy-13033

For batch execution, see: python -m run.run_batch --help
"""

from __future__ import annotations
import argparse
import json
import operator
import logging
import logging.config
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Annotated, TypedDict
from pydantic import BaseModel, Field


BASE_LOGGING_CONFIG = {
    "version": 1,
    "formatters": {
        "default": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        }
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "INFO",
            "formatter": "default",
        },
    },
    "root": {
        "handlers": ["console"],
        "level": "INFO",
    },
}

logging.config.dictConfig(BASE_LOGGING_CONFIG)


def setup_instance_logging(instance_id: str, log_dir: str = "logs"):
    """
    Create a file handler that logs to logs/{instance_id}.log
    Attach it to the root logger.
    """
    os.makedirs(log_dir, exist_ok=True)
    logfile = os.path.join(log_dir, f"{instance_id}.log")

    file_handler = logging.FileHandler(logfile)
    file_handler.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.addHandler(file_handler)

    return file_handler


class OverallState(TypedDict):
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    test_cmds: List[str]
    patch: Optional[str]
    test_patch: Optional[str]
    image_key: Optional[str]

    # Repo context (from utility agent)
    repo_path: str
    repo_files: List[str]
    repo_structure: Dict[str, Any]

    # Plans from planner agent
    localizer_plan: str
    reproducer_plan: str
    patch_editor_plan: str

    # Results from agents
    localizer_file: Annotated[List[str], operator.add]
    localizer_rationale: Annotated[List[str], operator.add]
    reproducer_status: Annotated[List[str], operator.add]
    patch_editor_modified_file: Annotated[List[str], operator.add]
    patch_editor_patch: Annotated[List[str], operator.add]
    done_count: Annotated[int, operator.add]


def run_instance(
    instance_id: str,
    instance: dict,
    model: str,
    log_dir: str = "logs",
    save_graph_png: bool = True,
    save_results: bool = True,
    save_predictions: bool = True,
    max_cost: float = 2.0,
):
    """
    Run each single SWE-bench instance.
    All run in docker containers (swebench images) for isolated execution.
    Uses self-planning mode where each agent generates their own plan.

    Args:
        instance_id: The instance ID
        instance: The instance metadata from SWE-bench
        model: The model name to use
        log_dir: Directory to save logs and results
        save_graph_png: Whether to save a PNG visualization of the graph
        save_results: Whether to save results to JSON file
        save_predictions: Whether to save predictions in SWE-bench format
        max_cost: Maximum cost per instance in USD
    """
    # per-instance file logging
    handler = setup_instance_logging(instance_id, log_dir)
    logging.info(f"--- Starting instance {instance_id} with model {model} ---")
    logging.info(f"Problem: {instance.get('problem_statement', '')[:200]}...")

    from graph.graph_builder import compile_graph
    from agent.logging_utils import ResultSaver

    # Detect provider from model name
    if ":" in model:
        model_name_full = model  # Already has provider prefix (e.g., "openai:gpt-5-mini")
    elif model.startswith("gpt-") or model.startswith("o1") or model.startswith("o3") or model.startswith("o4"):
        model_name_full = f"openai:{model}"
    else:
        model_name_full = f"anthropic:{model}"

    init_state = {
        "instance_id": instance["instance_id"],
        "repo": instance["repo"],
        "base_commit": instance["base_commit"],
        "problem_statement": instance.get("problem_statement", "") or "",
        "test_cmds": instance.get("test_cmds", []),
        "patch": instance.get("patch"),
        "test_patch": instance.get("test_patch"),
        "image_key": instance.get("image_key"),

        # Model configuration
        "model_name": model_name_full,

        # Log directory for saving outputs
        "log_dir": log_dir,

        # Cost limit per instance
        "max_cost": max_cost,

        # Repo context (will be populated by repo_utility node)
        "repo_path": "",
        "repo_files": [],
        "repo_structure": {},
        "keywords": {},
        "filtered_files": [],

        # Plans (will be populated by planner node)
        "localizer_plan": "",
        "reproducer_plan": "",
        "patch_editor_plan": "",

        # Feasibility check results
        "feasibility_status": None,
        "feasibility_score": None,
        "feasibility_details": None,

        # Plan refinement tracking
        "plan_refinement_count": 0,

        # Results (will be accumulated by parallel agents)
        "localizer_file": [],
        "localizer_rationale": [],
        "reproducer_status": [],
        "reproducer_output": [],
        "reproducer_script": None,
        "reproducer_expected": None,
        "reproducer_actual": None,
        "patch_editor_modified_file": [],
        "patch_editor_patch": [],
        "patch_editor_unified_diff": [],
        "done_count": 0,
    }

    logging.info("Compiling graph...")
    app = compile_graph()

    # optionally save graph visualization
    if save_graph_png:
        try:
            png_image = app.get_graph().draw_mermaid_png()
            png_path = os.path.join(log_dir, f"{instance_id}_graph.png")
            with open(png_path, "wb") as f:
                f.write(png_image)
            logging.info(f"Graph visualization saved to {png_path}")
        except Exception as e:
            logging.warning(f"Could not save graph PNG: {e}")

    # Run the graph
    logging.info("Invoking graph...")
    result = app.invoke(init_state)

    # Log final results
    logging.info("=" * 80)
    logging.info("FINAL RESULTS:")
    logging.info(f"  Localizer files: {result.get('localizer_file', [])}")
    logging.info(f"  Reproducer status: {result.get('reproducer_status', [])}")
    logging.info(f"  Patch editor modified: {result.get('patch_editor_modified_file', [])}")
    logging.info("=" * 80)

    if save_results:
        saver = ResultSaver(results_dir=log_dir, log_dir=log_dir)
        result_file = saver.save_result(instance_id, instance, result)
        logging.info(f"Results saved to: {result_file}")

    # Save predictions in SWE-bench compatible format
    if save_predictions:
        from run.common import save_predictions as save_pred, save_trajectory
        save_pred(Path(log_dir), instance_id, result, model_name=model)
        save_trajectory(Path(log_dir), instance_id, result, info={"model": model})
        logging.info(f"SWE-bench predictions saved to: {log_dir}/{instance_id}/{instance_id}.pred")

    # Generate trajectory graph visualization
    try:
        from agent.trajectory_visualizer import generate_trajectory_graph
        graph_files = generate_trajectory_graph(instance_id, log_dir)
        if graph_files.get("png"):
            logging.info(f"Trajectory graph (PNG) saved to: {graph_files['png']}")
        if graph_files.get("mermaid"):
            logging.info(f"Trajectory graph (Mermaid) saved to: {graph_files['mermaid']}")
    except Exception as e:
        logging.warning(f"Failed to generate trajectory graph: {e}")

    logging.info(f"--- Finished instance {instance_id} ---")

    root = logging.getLogger()  # clean up handler to avoid duplicates
    root.removeHandler(handler)
    handler.close()

    return result


class SweLiveInstance(BaseModel):
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: Optional[str] = ""
    test_cmds: List[str] = Field(default_factory=lambda: ["pytest -rA"])
    patch: Optional[str] = None
    test_patch: Optional[str] = None
    image_key: Optional[str] = None


def load_instance_from_jsonl(jsonl_path: str, instance_id: str) -> Dict[str, Any]:
    """Load a specific instance from a JSONL file."""
    p = Path(jsonl_path)
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        if data.get("instance_id") == instance_id:
            return SweLiveInstance(**data).model_dump()
    raise ValueError(f"Instance {instance_id} not found in {jsonl_path}")


def load_instance_from_swebench(subset: str, split: str, instance_id: str) -> Dict[str, Any]:
    """Load a specific instance from SWE-bench HuggingFace dataset."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Please install 'datasets' package: pip install datasets")

    # Map subset to dataset name
    dataset_mapping = {
        "lite": "princeton-nlp/SWE-bench_Lite",
        "verified": "princeton-nlp/SWE-bench_Verified",
        "full": "princeton-nlp/SWE-bench",
        "multimodal": "princeton-nlp/SWE-bench_Multimodal",
    }

    if subset not in dataset_mapping:
        raise ValueError(f"Unknown subset: {subset}. Choose from: {list(dataset_mapping.keys())}")

    dataset_name = dataset_mapping[subset]
    logging.info(f"Loading {dataset_name} split={split}")

    ds = load_dataset(dataset_name, split=split)

    # Find the instance
    for item in ds:
        if item["instance_id"] == instance_id:
            # Convert to our format
            from run.batch_instances import BatchInstance
            batch_instance = BatchInstance.from_swe_bench(dict(item))
            return batch_instance.to_dict()

    raise ValueError(f"Instance {instance_id} not found in {dataset_name} split={split}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="PLAgent - SWE-bench instance runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Instance source (mutually exclusive)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--jsonl",
        type=str,
        help="Path to SWE-bench or SWE-bench-Live JSONL file",
    )
    source_group.add_argument(
        "--swe-bench",
        type=str,
        choices=["lite", "verified", "full", "multimodal"],
        help="Load from SWE-bench HuggingFace dataset",
    )

    parser.add_argument(
        "--instance",
        type=str,
        required=True,
        help="Instance ID to run (e.g., astropy__astropy-13033)",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        choices=["dev", "test"],
        help="Dataset split (for --swe-bench)",
    )

    parser.add_argument(
        "--logdir",
        type=str,
        default="logs",
        help="Directory to store per-instance logs and predictions",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="claude-sonnet-4-20250514",
        help="Model to use",
    )

    parser.add_argument(
        "--no-predictions",
        action="store_true",
        help="Don't save SWE-bench compatible predictions",
    )

    parser.add_argument(
        "--max-cost",
        type=float,
        default=2.0,
        help="Maximum cost per instance in USD (default: $2.00)",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Load instance from appropriate source
    if args.jsonl:
        logging.info(f"Loading instance {args.instance} from {args.jsonl}")
        instance = load_instance_from_jsonl(args.jsonl, args.instance)
    else:
        logging.info(f"Loading instance {args.instance} from SWE-bench {args.swe_bench} ({args.split})")
        instance = load_instance_from_swebench(args.swe_bench, args.split, args.instance)

    logging.info("Using SELF-PLANNING mode (each agent generates their own plan)")
    logging.info("Tests will run in Docker containers (swebench images)")
    logging.info(f"Max cost per instance: ${args.max_cost:.2f}")
    logging.info(f"Logs will be saved to: {args.logdir}")
    os.makedirs(args.logdir, exist_ok=True)

    result = run_instance(
        args.instance,
        instance,
        args.model,
        log_dir=args.logdir,
        save_predictions=not args.no_predictions,
        max_cost=args.max_cost,
    )

    print("\n" + "=" * 80)
    print("EXECUTION COMPLETE")
    print("=" * 80)
    print(f"Instance: {args.instance}")
    print(f"Localizer files: {result.get('localizer_file', [])}")
    print(f"Reproducer status: {result.get('reproducer_status', [])}")
    print(f"Patch editor modified: {result.get('patch_editor_modified_file', [])}")
    if not args.no_predictions:
        print(f"Predictions: {args.logdir}/{args.instance}/{args.instance}.pred")
    print(f"Trajectory graph: {args.logdir}/{args.instance}_trajectory_graph.md")
    print("=" * 80)
