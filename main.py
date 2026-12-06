
import os
import json
import time
import argparse

from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from zero_shot import ZeroShot
from chain_of_thought import COT
from rag import RAG

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

# Screenshot directories in processing order
FOLDERS = [
    "Portal de ingresso",
    "Processos seletivos",
    "Página inicial",
]

SUPPORTED_IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".webp"
}

# Default model for each provider
DEFAULT_MODELS = {
    "openai": os.getenv("OPENAI_MODEL") or "gpt-4o",
    "ollama": "qwen3.5:9b"
}

# Models included in the full experiment
ALL_MODELS = [
    ("openai", "gpt-6.1-terra"),
    ("ollama", "qwen3-vl:4b"),
    ("ollama", "qwen3-vl:2b-instruct"),
]

# Prompting strategies
ALL_STRATEGIES = [
    "zero_shot",
    "cot",
    "rag"
]

# Accessibility criterion used in all experiments
CRITERION = (
    "Evaluate visual accessibility issues "
    "according to eMAG guidelines"
)


# ==========================================
# MODEL INITIALIZATION
# ==========================================

def create_model(provider: str, model_name: str):
    """Initialize a chat model with compatible parameters."""

    print(
        f"Initializing {provider}/{model_name}...",
        flush=True
    )

    if provider == "openai":
        config = {
            "model": model_name,
            "timeout": 120,
            "max_retries": 2
        }

        # Set temperature only for models that support it
        if model_name == "gpt-4o":
            config["temperature"] = 0

        return ChatOpenAI(**config)

    if provider == "ollama":
        return ChatOllama(
            model=model_name,
            base_url="http://localhost:11434",
            temperature=0,
            num_ctx=8192,
            num_predict=1024,
            reasoning=False,
            keep_alive="0s"
        )

    raise ValueError(
        f"Unsupported provider: {provider}"
    )

# ==========================================
# SCREENSHOT DISCOVERY
# ==========================================

def get_screenshots():
    """Find screenshots while preserving directory order."""

    screenshots = []

    for folder_name in FOLDERS:
        folder_path = DATA_DIR / folder_name

        if not folder_path.is_dir():
            print(
                f"Directory not found: {folder_path}",
                flush=True
            )
            continue

        images = sorted(
            (
                path
                for path in folder_path.rglob("*")
                if path.is_file()
                and path.suffix.lower()
                in SUPPORTED_IMAGE_EXTENSIONS
            ),
            key=lambda path: str(
                path.relative_to(folder_path)
            ).casefold()
        )

        print(
            f"{folder_name}: {len(images)} image(s)",
            flush=True
        )

        for image_path in images:
            screenshots.append({
                "folder": folder_name,
                "path": image_path
            })

    return screenshots


# ==========================================
# STRATEGY INITIALIZATION
# ==========================================

def create_strategy(strategy_name, model):
    """Initialize the selected prompting strategy."""

    print(
        f"Initializing strategy: {strategy_name}",
        flush=True
    )

    strategies = {
        "zero_shot": ZeroShot,
        "cot": COT,
        "rag": RAG
    }

    strategy_class = strategies[strategy_name]
    strategy = strategy_class(model)

    print(
        "Strategy initialized successfully.",
        flush=True
    )

    return strategy


# ==========================================
# RESULT PERSISTENCE
# ==========================================

def save_results(results, output_file):
    """Atomically save experiment results as JSON."""

    # Write to a temporary file before replacing the output
    temp_file = output_file.with_suffix(".json.tmp")

    temp_file.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )

    temp_file.replace(output_file)


# ==========================================
# EXPERIMENT EXECUTION
# ==========================================

def run_experiment(
    provider,
    model_name,
    strategy_name,
    screenshots,
    timestamp
):
    """Run one model-strategy combination on all screenshots."""

    print("\n" + "=" * 60, flush=True)
    print(f"Provider: {provider}", flush=True)
    print(f"Model: {model_name}", flush=True)
    print(f"Strategy: {strategy_name}", flush=True)
    print("=" * 60, flush=True)

    # Build a filesystem-safe model identifier
    safe_model = (
        model_name
        .replace(":", "-")
        .replace("/", "-")
    )

    output_file = OUTPUT_DIR / (
        f"{provider}_"
        f"{safe_model}_"
        f"{strategy_name}_"
        f"{timestamp}.json"
    )

    results = []

    # Initialize the model and prompting strategy
    try:
        model = create_model(provider, model_name)

        strategy = create_strategy(
            strategy_name,
            model
        )

    except Exception as exc:
        print(
            f"Initialization failed: {exc}",
            flush=True
        )
        return False

    # Process screenshots sequentially
    for index, item in enumerate(screenshots, start=1):
        image_path = item["path"]

        print(
            f"\n[{index}/{len(screenshots)}] "
            f"{item['folder']}/{image_path.name}",
            flush=True
        )

        start_time = time.perf_counter()

        try:
            print(
                "Sending screenshot to model...",
                flush=True
            )

            response = strategy.invoke(
                screenshot=str(image_path),
                criterion=CRITERION
            )

            answer = (
                response.get("answer", "")
                if isinstance(response, dict)
                else response
            )

            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(
                    "Model returned an empty response"
                )

            elapsed = time.perf_counter() - start_time

            print(
                f"Response received in {elapsed:.2f}s",
                flush=True
            )

            result = {
                "folder": item["folder"],
                "image": str(
                    image_path.relative_to(DATA_DIR)
                ),
                "provider": provider,
                "model": model_name,
                "strategy": strategy_name,
                "criterion": CRITERION,
                "status": "success",
                "execution_time_seconds": round(
                    elapsed, 2
                ),
                "response": response
            }

        except Exception as exc:
            elapsed = time.perf_counter() - start_time

            print(
                f"Evaluation failed: "
                f"{type(exc).__name__}: {exc}",
                flush=True
            )

            result = {
                "folder": item["folder"],
                "image": str(
                    image_path.relative_to(DATA_DIR)
                ),
                "provider": provider,
                "model": model_name,
                "strategy": strategy_name,
                "criterion": CRITERION,
                "status": "error",
                "execution_time_seconds": round(
                    elapsed, 2
                ),
                "error": str(exc)
            }

        results.append(result)

        # Persist progress after every evaluated screenshot
        save_results(results, output_file)

        print(
            "Result saved successfully.",
            flush=True
        )

    # Calculate experiment statistics
    successes = sum(
        result["status"] == "success"
        for result in results
    )

    errors = len(results) - successes

    print("\nExperiment completed.", flush=True)
    print(
        f"Successful evaluations: {successes}",
        flush=True
    )
    print(
        f"Failed evaluations: {errors}",
        flush=True
    )
    print(
        f"Results saved to: {output_file}",
        flush=True
    )

    return errors == 0


# ==========================================
# MAIN ENTRY POINT
# ==========================================

def main():
    """Parse CLI arguments and execute the experiment matrix."""

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate visual web accessibility using "
            "multiple models and prompting strategies."
        )
    )

    parser.add_argument(
        "--strategy",
        choices=ALL_STRATEGIES,
        default="zero_shot",
        help="Prompting strategy to execute"
    )

    parser.add_argument(
        "--provider",
        choices=["openai", "ollama"],
        default="openai",
        help="Model provider"
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model identifier"
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Run every model-strategy combination"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of screenshots per experiment"
    )

    args = parser.parse_args()

    # Select the full matrix or a single configuration
    if args.all:
        models = ALL_MODELS
        strategy_names = ALL_STRATEGIES
    else:
        model_name = (
            args.model
            or DEFAULT_MODELS[args.provider]
        )

        models = [(args.provider, model_name)]
        strategy_names = [args.strategy]

    # Discover screenshots from the configured directories
    screenshots = get_screenshots()

    if args.limit is not None:
        if args.limit < 1:
            parser.error(
                "--limit must be greater than zero"
            )

        screenshots = screenshots[:args.limit]

    if not screenshots:
        print("No screenshots found.")
        return

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Use one timestamp for the entire experiment batch
    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    total = (
        len(models)
        * len(strategy_names)
        * len(screenshots)
    )

    print(
        f"\nTotal planned evaluations: {total}",
        flush=True
    )

    completed = 0
    failed_experiments = 0

    # Execute each model-strategy combination
    for provider, model_name in models:
        for strategy_name in strategy_names:

            success = run_experiment(
                provider=provider,
                model_name=model_name,
                strategy_name=strategy_name,
                screenshots=screenshots,
                timestamp=timestamp
            )

            completed += 1

            if not success:
                failed_experiments += 1

            print(
                f"\nProcessed combinations: "
                f"{completed}/"
                f"{len(models) * len(strategy_names)}",
                flush=True
            )

    # Print the final execution summary
    print("\n" + "=" * 60)
    print("EXECUTION FINISHED")
    print("=" * 60)
    print(f"Total combinations: {completed}")
    print(f"Combinations with failures: {failed_experiments}")
    print(f"Results directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
