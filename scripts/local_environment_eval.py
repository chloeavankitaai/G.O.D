#!/usr/bin/env python3
"""
Manual environment evaluation script that reuses validator local env evaluation flow.

Edit the config constants below, then run:
    python -m scripts.manual_environment_eval
"""

import asyncio
import subprocess
import time

import validator.core.constants as vcst
from core.models.utility_models import EnvironmentDatasetType
from validator.evaluation.local_evaluation import run_evaluation_local_environment

# Override task timeout for local eval (production default is 60s, too tight for some games)
vcst.ENV_EVAL_TASK_TIMEOUT = 90


# --- Model Configuration ---
BASE_MODEL_NAME = "codellama/CodeLlama-7b-Instruct-hf"
LORA_MODEL_NAME = "gradients-io-tournaments/tournament-tourn_768016249c31033a_20260420-7f0c3b9e-9495-4029-89d5-0c7487a8de00-5GU4Xkd3"

# --- Evaluation Configuration ---
GAME_TO_EVAL = "liars_dice"
RANDOM_SEED = 42
GPU_ID = 0
NUM_ENV_SERVERS = vcst.ENV_EVAL_MAX_CONCURRENT_REQUESTS

async def run_evaluation() -> None:
    dataset_type = EnvironmentDatasetType(environment_name=GAME_TO_EVAL)
    model_to_eval = LORA_MODEL_NAME or BASE_MODEL_NAME

    print(f"🚀 Running local environment evaluation for: {model_to_eval}")
    print(f"🎮 Environment: {GAME_TO_EVAL}")
    print(f"🎯 GPU ID: {GPU_ID}")
    print(f"🌱 Eval seed: {RANDOM_SEED}")

    results = await run_evaluation_local_environment(
        models=[model_to_eval],
        original_model=BASE_MODEL_NAME,
        dataset_type=dataset_type,
        gpu_id=GPU_ID,
        eval_seed=RANDOM_SEED,
        num_env_servers=NUM_ENV_SERVERS,
    )

    result_obj = results.results.get(model_to_eval)
    if isinstance(result_obj, Exception):
        raise RuntimeError(f"Evaluation failed: {result_obj}")

    print("\n✅ Evaluation complete.")
    print(f"Result for {model_to_eval}: {result_obj.model_dump()}")


if __name__ == "__main__":
    start = time.perf_counter()
    asyncio.run(run_evaluation())
    elapsed = time.perf_counter() - start
    print(f"Evaluation took: {elapsed:.2f} seconds")
