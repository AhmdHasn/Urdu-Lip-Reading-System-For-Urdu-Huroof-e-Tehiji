import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)


class UrduLipReadingModel(nn.Module):

    def __init__(self, num_classes=40, num_visemes=13):
        super().__init__()

        # 3D CNN
        self.cnn3d = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),

            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),

            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2))
        )

        # Bidirectional LSTM
        self.bilstm = nn.LSTM(
            input_size=64,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        # Attention
        self.attention = nn.Sequential(
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        # Classifiers
        self.dropout = nn.Dropout(0.3)

        self.character_classifier = nn.Linear(256, num_classes)
        self.viseme_classifier = nn.Linear(256, num_visemes)

    def forward(self, x, lengths=None):

        # Input: [B, T, C, H, W]
        batch_size, seq_len, channels, height, width = x.shape

        # CNN input: [B, C, T, H, W]
        x = x.permute(0, 2, 1, 3, 4)

        x = self.cnn3d(x)

        # Spatial average pooling
        x = x.mean(dim=[3, 4])

        # [B, 64, T] -> [B, T, 64]
        x = x.permute(0, 2, 1)

        if lengths is None:
            lengths = torch.full(
                (batch_size,),
                seq_len,
                dtype=torch.long
            )

        lengths = lengths.cpu().long()

        # Packed sequence
        packed = pack_padded_sequence(
            x,
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        packed_output, _ = self.bilstm(packed)

        x, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=seq_len
        )

        # Attention
        attention_scores = self.attention(x).squeeze(-1)

        mask = (
            torch.arange(seq_len, device=x.device)[None, :]
            < lengths.to(x.device)[:, None]
        )

        attention_scores = attention_scores.masked_fill(
            ~mask, float("-inf")
        )

        attention_weights = F.softmax(
            attention_scores, dim=1
        )

        context = torch.sum(
            x * attention_weights.unsqueeze(-1),
            dim=1
        )

        context = self.dropout(context)

        character_logits = self.character_classifier(context)
        viseme_logits = self.viseme_classifier(context)

        return character_logits, viseme_logits


def load_model(checkpoint_path, device):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model = UrduLipReadingModel(
        num_classes=40,
        num_visemes=13
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    return model, checkpoint