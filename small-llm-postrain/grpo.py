import torch
from trl import GRPOConfig

OUTPUT_DIR = "data/OpenRS-GRPO"
SEED = 42
MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

training_config = GRPOConfig(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,
    seed=SEED,

    # Precision and model loading
    bf16=True,
    fp16=False,
    model_init_kwargs={
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "use_cache": False,
    },

    # Experiment 1: use the paper's selected 100-step checkpoint.
    max_steps=100,
    per_device_train_batch_size=6,
    gradient_accumulation_steps=12,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    num_generations=6,
    max_prompt_length=512,
    max_completion_length=4096,
    temperature=0.7,

    # Optimization
    learning_rate=1e-6,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine_with_min_lr",
    lr_scheduler_kwargs={"min_lr_rate": 0.1},
    max_grad_norm=1.0,
    optim="adamw_torch_fused",

    # Must match reward_funcs=[format_reward, accuracy_reward].
    reward_weights=[1.0, 2.0],

    # Colocated rollout generation for single-GPU RTX Blackwell 6000 (96 GB).
    use_vllm=True,
    vllm_mode="colocate",
    vllm_tensor_parallel_size=1,
    vllm_gpu_memory_utilization=0.30,
    vllm_max_model_length=5632,
    vllm_enable_sleep_mode=True,
    vllm_enforce_eager=True,

    # Logging and checkpoints
    logging_strategy="steps",
    logging_steps=1,
    logging_first_step=True,
    log_completions=True,
    save_strategy="steps",
    save_steps=25,
    save_total_limit=None,
    report_to="wandb",
    remove_unused_columns=False,
)
