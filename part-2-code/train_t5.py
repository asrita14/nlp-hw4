import os
import argparse
from tqdm import tqdm

import torch
import numpy as np
import wandb

from t5_utils import (
    initialize_model,
    initialize_optimizer_and_scheduler,
    save_model,
    load_model_from_checkpoint,
    setup_wandb,
)

from transformers import T5TokenizerFast
from load_data import load_t5_data
from utils import compute_metrics, save_queries_and_records

# ---------------------------------------------------------------------
# Globals
# ---------------------------------------------------------------------
TOKENIZER = T5TokenizerFast.from_pretrained("t5-small")
# Match your friend: use EOS as pad token
TOKENIZER.pad_token = TOKENIZER.eos_token
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
PAD_IDX = TOKENIZER.pad_token_id


# ---------------------------------------------------------------------
# Encoder freezing utilities
# ---------------------------------------------------------------------
def freeze_encoder(model):
    for name, param in model.named_parameters():
        if "encoder" in name:
            param.requires_grad = False


def unfreeze_encoder(model):
    for name, param in model.named_parameters():
        if "encoder" in name:
            param.requires_grad = True


# ---------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------
def get_args():
    """
    Arguments for training. You may choose to change or extend these as you see fit.
    """
    parser = argparse.ArgumentParser(description="T5 training loop")

    # Model hyperparameters
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="Whether to finetune T5 or not",
    )

    # Training hyperparameters
    parser.add_argument(
        "--optimizer_type",
        type=str,
        default="AdamW",
        choices=["AdamW"],
        help="What optimizer to use",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3e-4,  # friend-style default
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--scheduler_type",
        type=str,
        default="linear",
        choices=["none", "cosine", "linear"],
        help="Whether to use a LR scheduler and what type to use if so",
    )
    parser.add_argument(
        "--num_warmup_epochs",
        type=int,
        default=0,  # not really used anymore; we do % of steps
        help="(Unused) kept for compatibility; warmup is by steps now.",
    )
    parser.add_argument(
        "--max_n_epochs",
        type=int,
        default=25,
        help="How many epochs to train the model for",
    )
    parser.add_argument(
        "--patience_epochs",
        type=int,
        default=5,
        help=(
            "If validation performance stops improving, how many epochs "
            "should we wait before stopping?"
        ),
    )

    parser.add_argument(
        "--freeze_encoder_epochs",
        type=int,
        default=5,
        help="Number of initial epochs to keep encoder frozen",
    )

    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="If set, we will use wandb to keep track of experiments",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="experiment",
        help="How should we name this experiment?",
    )

    # Data hyperparameters
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--test_batch_size",
        type=int,
        default=16,
    )

    args = parser.parse_args()
    return args


# ---------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------
def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    best_f1 = -1.0
    epochs_since_improvement = 0

    model_type = "ft" if args.finetune else "scr"
    checkpoint_dir = os.path.join(
        "checkpoints", f"{model_type}_experiments", args.experiment_name
    )
    os.makedirs(checkpoint_dir, exist_ok=True)
    args.checkpoint_dir = checkpoint_dir

    experiment_name = args.experiment_name
    gt_sql_path = os.path.join("data", "dev.sql")
    gt_record_path = os.path.join("records", "ground_truth_dev.pkl")
    model_sql_path = os.path.join(
        "results", f"t5_{model_type}_{experiment_name}_dev.sql"
    )
    model_record_path = os.path.join(
        "records", f"t5_{model_type}_{experiment_name}_dev.pkl"
    )

    for epoch in range(args.max_n_epochs):
        # Unfreeze encoder after a few epochs, like your friend
        if epoch == args.freeze_encoder_epochs:
            unfreeze_encoder(model)
            print("Unfroze encoder!")

        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss was {tr_loss}")

        eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(
            args,
            model,
            dev_loader,
            gt_sql_path,
            model_sql_path,
            gt_record_path,
            model_record_path,
        )
        print(
            f"Epoch {epoch}: Dev loss: {eval_loss}, "
            f"Record F1: {record_f1}, Record EM: {record_em}, SQL EM: {sql_em}"
        )
        print(
            f"Epoch {epoch}: {error_rate * 100:.2f}% of the generated "
            f"outputs led to SQL errors"
        )

        if args.use_wandb:
            result_dict = {
                "train/loss": tr_loss,
                "dev/loss": eval_loss,
                "dev/record_f1": record_f1,
                "dev/record_em": record_em,
                "dev/sql_em": sql_em,
                "dev/error_rate": error_rate,
            }
            wandb.log(result_dict, step=epoch)

        # Early stopping based on record F1
        if record_f1 > best_f1:
            best_f1 = record_f1
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        # Always save "last"
        save_model(checkpoint_dir, model, best=False)
        # Save "best" whenever we improved
        if epochs_since_improvement == 0:
            save_model(checkpoint_dir, model, best=True)

        if epochs_since_improvement >= args.patience_epochs:
            break


def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss = 0.0
    total_tokens = 0

    for encoder_input, encoder_mask, _, decoder_targets, _ in tqdm(train_loader):
        optimizer.zero_grad()

        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        # Let T5 handle teacher forcing + loss
        outputs = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            labels=decoder_targets,
        )
        loss = outputs.loss  # scalar

        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        with torch.no_grad():
            # Count non-pad tokens in targets for averaging
            non_pad = decoder_targets != PAD_IDX
            num_tokens = non_pad.sum().item()
            total_loss += loss.item() * max(num_tokens, 1)
            total_tokens += max(num_tokens, 1)

    return total_loss / max(total_tokens, 1)


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------
def eval_epoch(
    args,
    model,
    dev_loader,
    gt_sql_pth,
    model_sql_path,
    gt_record_path,
    model_record_path,
):
    model.eval()

    total_loss = 0.0
    total_tokens = 0
    all_sql_predictions = []

    with torch.no_grad():
        for encoder_ids, encoder_mask, _, decoder_targets, _ in dev_loader:
            encoder_ids = encoder_ids.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            decoder_targets = decoder_targets.to(DEVICE)

            # 1) Loss with teacher forcing (T5 internal loss)
            outputs = model(
                input_ids=encoder_ids,
                attention_mask=encoder_mask,
                labels=decoder_targets,
            )
            loss = outputs.loss

            non_pad = decoder_targets != PAD_IDX
            num_tokens = non_pad.sum().item()
            total_loss += loss.item() * max(num_tokens, 1)
            total_tokens += max(num_tokens, 1)

            # 2) Generation for metrics
            # Keep it simple & greedy (like your friend)
            gen_ids = model.generate(
                input_ids=encoder_ids,
                attention_mask=encoder_mask,
                max_new_tokens=256,
            )

            decoded_batch = TOKENIZER.batch_decode(
                gen_ids, skip_special_tokens=True
            )

            # Simple, safe SQL post-processing: just trim at first ';'
            for s in decoded_batch:
                s = s.strip()
                if ";" in s:
                    s = s.split(";", 1)[0] + ";"
                all_sql_predictions.append(s)

    avg_loss = total_loss / max(total_tokens, 1)

    # Save and compute metrics
    save_queries_and_records(all_sql_predictions, model_sql_path, model_record_path)
    sql_em, record_em, record_f1, model_error_msgs = compute_metrics(
        gt_sql_pth, model_sql_path, gt_record_path, model_record_path
    )
    error_rate = sum(1 for e in model_error_msgs if e != "") / len(model_error_msgs)

    return avg_loss, record_f1, record_em, sql_em, error_rate


# ---------------------------------------------------------------------
# Test inference
# ---------------------------------------------------------------------
def test_inference(args, model, test_loader, model_sql_path, model_record_path):
    """
    Inference on test set.

    Generates SQL queries for each NL query in test.nl and saves:
        - model_sql_path (.sql)
        - model_record_path (.pkl, via save_queries_and_records)
    """
    model.eval()
    generated_sql = []

    with torch.no_grad():
        for encoder_input, encoder_mask, _ in tqdm(test_loader):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)

            gen_ids = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                max_new_tokens=256,
            )
            decoded_batch = TOKENIZER.batch_decode(
                gen_ids, skip_special_tokens=True
            )

            for s in decoded_batch:
                s = s.strip()
                if ";" in s:
                    s = s.split(";", 1)[0] + ";"
                generated_sql.append(s)

    save_queries_and_records(generated_sql, model_sql_path, model_record_path)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    # Get key arguments
    args = get_args()
    if args.use_wandb:
        setup_wandb(args)

    # Load data + model
    train_loader, dev_loader, test_loader = load_t5_data(
        args.batch_size, args.test_batch_size
    )
    model = initialize_model(args)

    # Freeze encoder for first few epochs
    if args.freeze_encoder_epochs > 0:
        freeze_encoder(model)
        print(f"Encoder frozen for first {args.freeze_encoder_epochs} epochs")

    optimizer, scheduler = initialize_optimizer_and_scheduler(
        args, model, len(train_loader)
    )

    # Train
    train(args, model, train_loader, dev_loader, optimizer, scheduler)

    # Evaluate best checkpoint on dev + run on test
    model = load_model_from_checkpoint(args, best=True)
    model.eval()

    model_type = "ft" if args.finetune else "scr"
    experiment_name = args.experiment_name

    # Dev set evaluation (for reporting Table 4)
    gt_sql_path = os.path.join("data", "dev.sql")
    gt_record_path = os.path.join("records", "ground_truth_dev.pkl")
    model_sql_path = os.path.join(
        "results", f"t5_{model_type}_{experiment_name}_dev.sql"
    )
    model_record_path = os.path.join(
        "records", f"t5_{model_type}_{experiment_name}_dev.pkl"
    )

    dev_loss, dev_record_f1, dev_record_em, dev_sql_em, dev_error_rate = eval_epoch(
        args,
        model,
        dev_loader,
        gt_sql_path,
        model_sql_path,
        gt_record_path,
        model_record_path,
    )
    print(
        f"Dev set results: Loss: {dev_loss}, "
        f"Record F1: {dev_record_f1}, Record EM: {dev_record_em}, SQL EM: {dev_sql_em}"
    )
    print(
        f"Dev set results: {dev_error_rate * 100:.2f}% of the generated "
        f"outputs led to SQL errors"
    )

    # Test set inference (for submission)
    model_sql_path_test = os.path.join(
        "results", f"t5_{model_type}_{experiment_name}_test.sql"
    )
    model_record_path_test = os.path.join(
        "records", f"t5_{model_type}_{experiment_name}_test.pkl"
    )
    test_inference(args, model, test_loader, model_sql_path_test, model_record_path_test)


if __name__ == "__main__":
    main()
