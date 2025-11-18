import os

import torch
from transformers import T5ForConditionalGeneration, T5Config
import transformers
import wandb

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_wandb(args):
    if args.use_wandb:
        wandb.init(
            project="hw4_t5_text2sql",
            name=args.experiment_name,
            config=vars(args),
        )


def initialize_model(args):
    """
    Initialize T5 model.
    If args.finetune is True, we load pretrained t5-small.
    Otherwise, we initialize from scratch with the same config.
    """
    model_name = "t5-small"
    if args.finetune:
        model = T5ForConditionalGeneration.from_pretrained(model_name)
    else:
        config = T5Config.from_pretrained(model_name)
        model = T5ForConditionalGeneration(config)

    model.to(DEVICE)

    # Ensure pad token id is set (we use EOS as pad in train_t5)
    if model.config.pad_token_id is None:
        # Default T5 pad token is usually 0, but we keep it flexible
        model.config.pad_token_id = 0

    return model


def mkdir(dirpath):
    if not os.path.exists(dirpath):
        try:
            os.makedirs(dirpath)
        except FileExistsError:
            pass


def save_model(checkpoint_dir, model, best):
    """
    Save model checkpoint to be able to load later.
    """
    mkdir(checkpoint_dir)
    fname = "best.pt" if best else "last.pt"
    save_path = os.path.join(checkpoint_dir, fname)
    torch.save(model.state_dict(), save_path)


def load_model_from_checkpoint(args, best):
    """
    Load model from checkpoint (best or last) and return it.
    """
    model_type = "ft" if args.finetune else "scr"
    checkpoint_dir = args.checkpoint_dir  # set in train()
    fname = "best.pt" if best else "last.pt"
    path = os.path.join(checkpoint_dir, fname)

    model = initialize_model(args)
    if os.path.exists(path):
        state_dict = torch.load(path, map_location=DEVICE)
        model.load_state_dict(state_dict)
    else:
        print(
            f"[Warning] Checkpoint {path} does not exist, "
            "returning freshly initialized model."
        )
    return model


def initialize_optimizer_and_scheduler(args, model, epoch_length):
    optimizer = initialize_optimizer(args, model)
    scheduler = initialize_scheduler(args, optimizer, epoch_length)
    return optimizer, scheduler


def initialize_optimizer(args, model):
    decay_parameters = get_parameter_names(
        model, transformers.pytorch_utils.ALL_LAYERNORM_LAYERS
    )
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if (n in decay_parameters and p.requires_grad)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if (n not in decay_parameters and p.requires_grad)
            ],
            "weight_decay": 0.0,
        },
    ]

    if args.optimizer_type == "AdamW":
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=args.learning_rate,
            eps=1e-8,
            betas=(0.9, 0.999),
        )
    else:
        raise NotImplementedError("Only AdamW is supported for now.")

    return optimizer


def initialize_scheduler(args, optimizer, epoch_length):
    # Use total training steps and do ~5% warmup by steps
    num_training_steps = epoch_length * args.max_n_epochs
    num_warmup_steps = int(0.05 * num_training_steps)

    if args.scheduler_type == "none":
        return None
    elif args.scheduler_type == "cosine":
        return transformers.get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps, num_training_steps
        )
    elif args.scheduler_type == "linear":
        return transformers.get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps, num_training_steps
        )
    else:
        raise NotImplementedError


def get_parameter_names(model, forbidden_layer_types):
    result = []
    for name, child in model.named_children():
        result += [
            f"{name}.{n}"
            for n in get_parameter_names(child, forbidden_layer_types)
            if not isinstance(child, tuple(forbidden_layer_types))
        ]
    # Add model specific parameters (defined with nn.Parameter) since they are not in any child.
    result += list(model._parameters.keys())
    return result
