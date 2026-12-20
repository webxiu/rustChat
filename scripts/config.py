"""
scripts/config.py —— 引擎端（Python）参数默认值总表（唯一配置源）

和桌面端的 src/params.rs 完全分开、互不引用：
- 本文件只管「不经过桌面界面、在命令行直接跑 `python -m scripts.xxx`」时的 argparse 默认值，
  所有脚本都写 `default=CFG["参数名"]` 从对应的字典里取，改这里一处即生效；
- 用桌面界面跑时，界面会把每个参数都显式作为命令行参数传入，以 src/params.rs 为准，本文件不参与。

约定：
- 键名 = argparse 参数名的蛇形写法（--max-seq-len → "max_seq_len"，短选项 -i/--source 取长名 "source"）；
- 值为 None 表示「由脚本运行时决定」（例如 SFT 从 base checkpoint 继承）；
- 只收命令行参数默认值；模型 / 训练逻辑里的常量（如 gpt.py 的 softcap、common.py 的 dtype 检测）不在这里。
"""

# scripts/base_train.py —— 预训练
BASE_TRAIN = {
    "run": "dummy",
    "device_type": "",
    "fp8": False,
    "fp8_recipe": "tensorwise",
    "depth": 20,
    "aspect_ratio": 64,
    "head_dim": 128,
    "max_seq_len": 2048,
    "window_pattern": "SSSL",
    "num_iterations": -1,
    "target_flops": -1.0,
    "target_param_data_ratio": 12,
    "device_batch_size": 32,
    "total_batch_size": -1,
    "embedding_lr": 0.3,
    "unembedding_lr": 0.008,
    "weight_decay": 0.28,
    "matrix_lr": 0.02,
    "scalar_lr": 0.5,
    "warmup_steps": 40,
    "warmdown_ratio": 0.65,
    "final_lr_frac": 0.05,
    "resume_from_step": -1,
    "eval_every": 250,
    "eval_tokens": 80 * 524288,
    "core_metric_every": 2000,
    "core_metric_max_per_task": 500,
    "sample_every": 2000,
    "save_every": -1,
    "model_tag": None,
}

# scripts/base_eval.py —— 基础评估
BASE_EVAL = {
    "eval": "core,bpb,sample",
    "model_tag": None,
    "step": None,
    "max_per_task": -1,
    "device_batch_size": 32,
    "split_tokens": 40 * 524288,
    "device_type": "",
}

# scripts/tok_train.py —— 分词器训练
TOK_TRAIN = {
    "max_chars": 2_000_000_000,
    "doc_cap": 10_000,
    "vocab_size": 32768,
}

# scripts/chat_sft.py —— SFT
CHAT_SFT = {
    "run": "dummy",
    "device_type": "",
    "model_tag": None,
    "model_step": None,
    "load_optimizer": 1,
    "num_iterations": -1,
    "max_seq_len": None,       # None = 继承预训练
    "device_batch_size": None, # None = 继承预训练
    "total_batch_size": None,  # None = 继承预训练
    "embedding_lr": None,      # None = 继承预训练
    "unembedding_lr": None,    # None = 继承预训练
    "matrix_lr": None,         # None = 继承预训练
    "init_lr_frac": 0.8,
    "warmup_ratio": 0.0,
    "warmdown_ratio": 0.5,
    "final_lr_frac": 0.0,
    "eval_every": 200,
    "eval_tokens": 40 * 524288,
    "chatcore_every": 200,
    "chatcore_max_cat": -1,
    "chatcore_max_sample": 24,
    "mmlu_epochs": 3,
    "gsm8k_epochs": 4,
}

# scripts/chat_rl.py —— RL（GRPO）
CHAT_RL = {
    "run": "dummy",
    "device_type": "",
    "model_tag": None,
    "model_step": None,
    "num_epochs": 1,
    "device_batch_size": 8,
    "examples_per_step": 16,
    "num_samples": 16,
    "max_new_tokens": 256,
    "temperature": 1.0,
    "top_k": 50,
    "embedding_lr": 0.2,
    "unembedding_lr": 0.004,
    "matrix_lr": 0.02,
    "weight_decay": 0.0,
    "init_lr_frac": 0.05,
    "eval_every": 60,
    "eval_examples": 400,
    "save_every": 60,
}

# scripts/chat_eval.py —— 对话评测
CHAT_EVAL = {
    "task_name": None,
    "temperature": 0.0,
    "max_new_tokens": 512,
    "num_samples": 1,
    "top_k": 50,
    "batch_size": 8,
    "model_tag": None,
    "step": None,
    "max_problems": None,
    "device_type": "",
}

# scripts/chat_cli.py —— 命令行对话客户端
CHAT_CLI = {
    "source": "sft",
    "model_tag": None,
    "step": None,
    "prompt": "",
    "temperature": 0.6,
    "top_k": 50,
    "device_type": "",
}

# scripts/infer_bench.py —— 推理基准
INFER_BENCH = {
    "source": "base",
    "model_tag": None,
    "step": None,
    "prompt_tokens": 2048,
    "decode_tokens": 256,
    "batch_sizes": "1,8,32,128",
    "temperature": 0.0,
}

# scripts/prepare_dataset.py —— 自定义数据集导入
PREPARE_DATASET = {
    "file": None,
    "text_file": None,
}
