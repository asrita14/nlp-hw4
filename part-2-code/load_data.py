import os

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download("punkt")
from transformers import T5TokenizerFast
import torch

# Use t5-small tokenizer consistently
TOKENIZER = T5TokenizerFast.from_pretrained("t5-small")
# Match training: use EOS as pad token
TOKENIZER.pad_token = TOKENIZER.eos_token
PAD_IDX = TOKENIZER.pad_token_id

# We use an extra_id token as BOS for the decoder
BOS_TOKEN = "<extra_id_0>"
BOS_ID = TOKENIZER.convert_tokens_to_ids(BOS_TOKEN)
if BOS_ID is None:
    # Fallback: first extra_id
    BOS_ID = TOKENIZER.encode(BOS_TOKEN)[0]


def load_lines(path):
    with open(path, "r") as f:
        lines = [line.strip() for line in f.readlines()]
    return lines


class T5Dataset(Dataset):
    """
    Dataset for T5 text-to-SQL fine-tuning.

    - split = "train" or "dev": we have both NL and SQL.
    - split = "test": only NL; we don't have SQL targets.
    """

    def __init__(self, data_folder, split):
        self.data_folder = data_folder
        self.split = split  # "train", "dev", or "test"

        # Paths
        nl_path = os.path.join(data_folder, f"{split}.nl")
        self.nl_lines = load_lines(nl_path)

        if split != "test":
            sql_path = os.path.join(data_folder, f"{split}.sql")
            self.sql_lines = load_lines(sql_path)
            assert len(self.nl_lines) == len(
                self.sql_lines
            ), "NL & SQL file length mismatch"
        else:
            self.sql_lines = None

        self.encoder_ids = []
        self.encoder_masks = []
        self.decoder_inputs = []
        self.decoder_targets = []
        self.initial_decoder_inputs = []

        self.process_data()

    def process_data(self):
        """
        Tokenize NL and SQL and create tensors for encoder/decoder.
        """

        for i, nl in enumerate(self.nl_lines):
            # 1. Encoder input: natural language + prompt
            encoder_text = (
                "translate the following question about the flights database "
                "into a valid SQL query: "
                + nl
            )

            enc = TOKENIZER(
                encoder_text,
                truncation=True,
                max_length=256,
                padding=False,
            )

            enc_ids = torch.tensor(enc["input_ids"], dtype=torch.long)
            enc_mask = torch.tensor(enc["attention_mask"], dtype=torch.long)

            if self.split != "test":
                sql = self.sql_lines[i]

                # IMPORTANT: append EOS so T5 learns when to stop
                dec = TOKENIZER(
                    sql + TOKENIZER.eos_token,
                    truncation=True,
                    max_length=256,
                    padding=False,
                )
                target_ids = torch.tensor(dec["input_ids"], dtype=torch.long)

                # decoder_inputs = BOS + target[:-1]
                if target_ids.numel() > 1:
                    dec_in_body = target_ids[:-1]
                else:
                    dec_in_body = torch.tensor([], dtype=torch.long)

                decoder_input_ids = torch.cat(
                    [torch.tensor([BOS_ID], dtype=torch.long), dec_in_body]
                )

                self.decoder_targets.append(target_ids)
                self.decoder_inputs.append(decoder_input_ids)
                self.initial_decoder_inputs.append(
                    torch.tensor([BOS_ID], dtype=torch.long)
                )
            else:
                # Test split: no SQL targets
                self.decoder_targets.append(torch.tensor([], dtype=torch.long))
                self.decoder_inputs.append(torch.tensor([BOS_ID], dtype=torch.long))
                self.initial_decoder_inputs.append(
                    torch.tensor([BOS_ID], dtype=torch.long)
                )

            self.encoder_ids.append(enc_ids)
            self.encoder_masks.append(enc_mask)

    def __len__(self):
        return len(self.nl_lines)

    def __getitem__(self, idx):
        if self.split != "test":
            return (
                self.encoder_ids[idx],
                self.encoder_masks[idx],
                self.decoder_inputs[idx],
                self.decoder_targets[idx],
                self.initial_decoder_inputs[idx],
            )
        else:
            return (
                self.encoder_ids[idx],
                self.encoder_masks[idx],
                self.initial_decoder_inputs[idx],
            )


def normal_collate_fn(batch):
    """
    For train/dev: pad encoder & decoder sequences.
    """
    # batch is list of 5-tuples
    enc_ids_list, enc_mask_list, dec_in_list, dec_tgt_list, init_dec_list = zip(*batch)

    pad_id = PAD_IDX

    # Pad encoder
    enc_ids_padded = pad_sequence(
        enc_ids_list, batch_first=True, padding_value=pad_id
    )
    enc_mask_padded = pad_sequence(
        enc_mask_list, batch_first=True, padding_value=0
    )

    # Pad decoder inputs and targets
    dec_in_padded = pad_sequence(
        dec_in_list, batch_first=True, padding_value=pad_id
    )
    dec_tgt_padded = pad_sequence(
        dec_tgt_list, batch_first=True, padding_value=pad_id
    )

    # Initial decoder inputs (BOS) – shape Bx1
    init_dec_padded = pad_sequence(
        init_dec_list, batch_first=True, padding_value=pad_id
    )

    return (
        enc_ids_padded,
        enc_mask_padded,
        dec_in_padded,
        dec_tgt_padded,
        init_dec_padded,
    )


def test_collate_fn(batch):
    """
    For test: no decoder targets; we only need encoder & initial decoder token.
    """
    enc_ids_list, enc_mask_list, init_dec_list = zip(*batch)
    pad_id = PAD_IDX

    enc_ids_padded = pad_sequence(
        enc_ids_list, batch_first=True, padding_value=pad_id
    )
    enc_mask_padded = pad_sequence(
        enc_mask_list, batch_first=True, padding_value=0
    )
    init_dec_padded = pad_sequence(
        init_dec_list, batch_first=True, padding_value=pad_id
    )

    return enc_ids_padded, enc_mask_padded, init_dec_padded


def get_dataloader(batch_size, split):
    data_folder = "data"
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(
        dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn
    )
    return dataloader


def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    return train_loader, dev_loader, test_loader


def load_prompting_data(data_folder):
    """
    Minimal implementation so prompting.py can run if needed.
    For now, we just load raw lines.
    """
    train_x = load_lines(os.path.join(data_folder, "train.nl"))
    train_y = load_lines(os.path.join(data_folder, "train.sql"))
    dev_x = load_lines(os.path.join(data_folder, "dev.nl"))
    dev_y = load_lines(os.path.join(data_folder, "dev.sql"))
    test_x = load_lines(os.path.join(data_folder, "test.nl"))
    return train_x, train_y, dev_x, dev_y, test_x
