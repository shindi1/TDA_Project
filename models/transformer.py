import re
import math
import collections
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PAD, UNK = "<PAD>", "<UNK>"
MAX_LEN = 128
MIN_FREQ = 2


def clean_text(text):
    text = text.replace("\\", " ")
    text = re.sub(r"&[a-zA-Z]+;", " ", text)
    text = re.sub(r"#\d+;", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def build_vocab(train_data, min_freq=MIN_FREQ):
    counter = collections.Counter()
    for ex in train_data:
        counter.update(clean_text(ex["text"]).split())
    vocab = {PAD: 0, UNK: 1}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def tokenize(text, vocab, max_len=MAX_LEN):
    tokens = clean_text(text).split()[:max_len]
    ids = [vocab.get(t, vocab[UNK]) for t in tokens]
    ids += [vocab[PAD]] * (max_len - len(ids))
    return ids


class AGNewsDataset(Dataset):
    def __init__(self, hf_data, vocab):
        self.texts = [tokenize(ex["text"], vocab) for ex in hf_data]
        self.labels = [ex["label"] for ex in hf_data]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.texts[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class TextDataset(Dataset):
    """Generic dataset for (text, label) lists — used for pruned CSV data."""

    def __init__(self, texts, labels, vocab):
        self.texts = [tokenize(t, vocab) for t in texts]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.texts[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=MAX_LEN):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class BaselineTransformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_ff=256,
        num_classes=4,
        max_len=MAX_LEN,
        dropout=0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids):
        pad_mask = input_ids == 0
        x = self.embedding(input_ids)
        x = self.pos_enc(x)
        x = self.dropout(x)
        x = self.transformer(x, src_key_padding_mask=pad_mask)
        mask_exp = (~pad_mask).unsqueeze(-1).float()
        x = (x * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1)
        return self.classifier(x)


if __name__ == "__main__":
    pass
