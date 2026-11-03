"""Neural forecasters. Every model maps a window B x L x F to one standardised next-day return (B).

  lstm / gru   : recurrent stack (num_layers, hidden H) -> last time step -> dropout -> linear
  cnnlstm      : Conv1d(F->32, k=3) + ReLU -> LSTM stack -> last step -> dropout -> linear   (hybrid)
  transformer  : linear embedding (F->d) + learned positions -> Transformer encoder
                 (layers, 4 heads, feed-forward 2d) -> last token -> dropout -> linear
"""
import torch
import torch.nn as nn


class RNNForecaster(nn.Module):
    def __init__(self, n_features, hidden=64, layers=1, dropout=0.2, arch="lstm"):
        super().__init__()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[arch]
        self.rnn = rnn_cls(n_features, hidden, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)                                   # B x L x H
        return self.head(self.drop(out[:, -1])).squeeze(-1)    # B


class CNNLSTMForecaster(nn.Module):
    def __init__(self, n_features, hidden=64, layers=1, dropout=0.2, channels=32, kernel=3):
        super().__init__()
        self.conv = nn.Conv1d(n_features, channels, kernel, padding=kernel // 2)
        self.act = nn.ReLU()
        self.rnn = nn.LSTM(channels, hidden, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        z = self.act(self.conv(x.transpose(1, 2))).transpose(1, 2)   # B x L x C
        out, _ = self.rnn(z)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


class TransformerForecaster(nn.Module):
    def __init__(self, n_features, hidden=32, layers=2, dropout=0.2, heads=4, max_len=256):
        super().__init__()
        self.embed = nn.Linear(n_features, hidden)
        self.pos = nn.Parameter(torch.randn(1, max_len, hidden) * 0.02)
        enc = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.embed(x) + self.pos[:, : x.shape[1]]
        h = self.encoder(h)                                   # B x L x d
        return self.head(self.drop(h[:, -1])).squeeze(-1)


def build_model(arch, n_features, hidden=64, layers=1, dropout=0.2):
    if arch in ("lstm", "gru"):
        return RNNForecaster(n_features, hidden, layers, dropout, arch)
    if arch == "cnnlstm":
        return CNNLSTMForecaster(n_features, hidden, layers, dropout)
    if arch == "transformer":
        return TransformerForecaster(n_features, hidden, layers, dropout)
    raise ValueError(arch)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def shape_table(model, lookback, n_features, batch=64):
    """Output shape and parameter count of every top-level block (for the report's architecture table)."""
    rows, hooks = [("Input window", (batch, lookback, n_features), 0)], []

    def hook(name, mod):
        def fn(_m, _inp, out):
            o = out[0] if isinstance(out, tuple) else out
            desc = name
            if isinstance(mod, (nn.LSTM, nn.GRU)):
                desc = f"{type(mod).__name__} x{mod.num_layers} (hidden {mod.hidden_size})"
            elif isinstance(mod, nn.TransformerEncoder):
                desc = f"Transformer encoder x{len(mod.layers)}"
            elif isinstance(mod, nn.Conv1d):
                desc = f"Conv1d (k={mod.kernel_size[0]}, {mod.out_channels} ch)"
            elif isinstance(mod, nn.ReLU):
                desc = "ReLU"
            elif isinstance(mod, nn.Dropout):
                desc = "Last time step + dropout"
            elif isinstance(mod, nn.Linear):
                desc = "Linear head" if name == "head" else f"Linear embedding ({name})"
            rows.append((desc, tuple(o.shape), count_params(mod)))
        return fn

    for name, mod in model.named_children():
        hooks.append(mod.register_forward_hook(hook(name, mod)))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(batch, lookback, n_features))
    for h in hooks:
        h.remove()
    other = count_params(model) - sum(r[2] for r in rows)
    if other:
        rows.append(("Learned positional embedding", "", other))
    rows.append(("Total trainable", "", count_params(model)))
    return rows
