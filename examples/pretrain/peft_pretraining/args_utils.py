import os
from datetime import datetime

from loguru import logger


def check_args_torchrun_main(args):
    if args.run_name is None:
        opt = args.optimizer.lower()
        if "adamw" in opt and "apollo" not in opt and "galore" not in opt:
            args.run_name = (
                f"{args.optimizer}-lr-{args.lr}-min_lr_ratio-{args.min_lr_ratio}-wd-{args.weight_decay}"
                f"-warmup-{args.warmup_steps}-max_length-{args.max_length}-bs-{args.batch_size}"
            )
        elif "poet" in opt:
            args.run_name = (
                f"{args.optimizer}-lr-{args.lr}-poet_lr-{args.poet_lr}-min_lr_ratio-{args.min_lr_ratio}"
                f"-wd-{args.weight_decay}-warmup-{args.warmup_steps}-max_length-{args.max_length}"
                f"-bs-{args.batch_size}-block_size-{args.poet_block_size}"
            )
            if args.poet_mem_efficient_mode:
                args.run_name += "-mem_efficient_mode"
        elif "apollo" in opt:
            args.run_name = (
                f"{args.optimizer}-lr-{args.lr}-apollo_scale-{getattr(args, 'apollo_scale', 1.0)}"
                f"-rank-{getattr(args, 'apollo_rank', 128)}"
                f"-scale_type-{getattr(args, 'apollo_scale_type', 'channel')}"
                f"-proj-{getattr(args, 'apollo_proj', 'random')}"
                f"-update_proj_gap-{getattr(args, 'apollo_update_proj_gap', 200)}"
                f"-warmup-{args.warmup_steps}-max_length-{args.max_length}-bs-{args.batch_size}"
            )
        elif "galore" in opt:
            args.run_name = (
                f"{args.optimizer}-lr-{args.lr}-galore_scale-{getattr(args, 'galore_scale', 0.25)}"
                f"-rank-{getattr(args, 'galore_rank', 128)}"
                f"-update_proj_gap-{getattr(args, 'galore_update_proj_gap', 200)}"
                f"-warmup-{args.warmup_steps}-max_length-{args.max_length}-bs-{args.batch_size}"
            )
        elif opt in ("muon", "muon8bit", "fira", "scale"):
            args.run_name = (
                f"{args.optimizer}-lr-{args.lr}-min_lr_ratio-{args.min_lr_ratio}-wd-{args.weight_decay}"
                f"-warmup-{args.warmup_steps}-max_length-{args.max_length}-bs-{args.batch_size}"
            )
        elif opt == "subpolar":
            args.run_name = (
                f"{args.optimizer}-lr-{args.lr}-r-{getattr(args, 'subpolar_rank', 128)}"
                f"-rule-{getattr(args, 'subpolar_rank_rule', 'fixed')}"
                f"-wd-{args.weight_decay}-max_length-{args.max_length}-bs-{args.batch_size}"
            )
        else:
            raise ValueError(f"Optimizer {args.optimizer} not supported")

        if getattr(args, "poet_use_rmsnorm", False):
            args.run_name += "-use_rmsnorm"

    if args.save_dir is None:
        args.save_dir = (
            f"checkpoints/{args.model_config.split('/')[-1].rstrip('.json')}-"
            f"{args.run_name}-{datetime.now().strftime('%Y-%m-%d-%H')}h"
        )

    if args.tags is not None:
        args.tags = args.tags.split(",")

    if args.total_batch_size is None:
        args.gradient_accumulation = args.gradient_accumulation or 1
        args.total_batch_size = args.batch_size * args.gradient_accumulation

    assert args.total_batch_size % args.batch_size == 0, "total_batch_size must be divisible by batch_size"

    if args.max_train_tokens is not None:
        args.num_training_steps = args.max_train_tokens // args.total_batch_size
        logger.info(f"Training for {args.num_training_steps} update steps")

    if args.continue_from is not None:
        assert os.path.exists(args.continue_from), f"--continue_from={args.continue_from} does not exist"

    if args.dtype in ["fp16", "float16"]:
        raise NotImplementedError("fp16 is not supported in torchrun_main.py; use bf16 or fp32.")

    return args
