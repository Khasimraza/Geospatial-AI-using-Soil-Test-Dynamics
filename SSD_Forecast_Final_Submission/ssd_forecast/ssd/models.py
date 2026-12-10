"""Neural forecasters. All output the scaled change from the issue state for
each horizon, so a zero output reproduces persistence.

PixelLSTM   point-wise sequence model; no spatial context
UNetCNN     2D U-Net over the stacked history; spatial context, time as channels
ConvLSTMNet recurrent over time at half resolution with a full-resolution decoder;
            spatial and temporal context together
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_STATIC = 6      # see data.STATIC_NAMES
N_EXTRA = 1       # land mask (gridded models)


class PixelLSTM(nn.Module):
    def __init__(self, n_dyn=2, n_static=N_STATIC, hidden=64, layers=2, n_out=3, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_dyn, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, n_out))

    def forward(self, seq, stat):
        out, _ = self.lstm(seq)
        return self.head(torch.cat([out[:, -1], stat], dim=1))


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU())


class UNetCNN(nn.Module):
    def __init__(self, lookback, n_static=N_STATIC + N_EXTRA, base=32, n_out=3, dropout=0.1):
        super().__init__()
        cin = lookback + n_static
        self.e1 = _block(cin, base)
        self.e2 = _block(base, base * 2)
        self.e3 = _block(base * 2, base * 4)
        self.drop = nn.Dropout2d(dropout)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = _block(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = _block(base * 2, base)
        self.out = nn.Conv2d(base, n_out, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, hist, static):
        # hist (B, L, H, W), static (B, S, H, W); H and W divisible by 4
        x = torch.cat([hist, static], 1)
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.drop(self.e3(F.max_pool2d(e2, 2)))
        d2 = self.d2(torch.cat([self.u2(e3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


class ConvLSTMCell(nn.Module):
    def __init__(self, cin, hidden, k=3):
        super().__init__()
        self.hidden = hidden
        self.conv = nn.Conv2d(cin + hidden, 4 * hidden, k, padding=k // 2)
        with torch.no_grad():   # forget-gate bias of 1 keeps early memory
            self.conv.bias.zero_()
            self.conv.bias[hidden:2 * hidden] = 1.0

    def forward(self, x, h, c):
        i, f, g, o = self.conv(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class ConvLSTMNet(nn.Module):
    def __init__(self, n_static=N_STATIC + N_EXTRA, enc=16, hidden=32, n_out=3):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(2, enc, 3, padding=1), nn.GELU())
        self.down = nn.Sequential(nn.Conv2d(enc + n_static, hidden, 3, stride=2, padding=1), nn.GELU())
        self.cell = ConvLSTMCell(hidden, hidden)
        self.up = nn.ConvTranspose2d(hidden, hidden, 2, stride=2)
        self.dec = nn.Sequential(
            nn.Conv2d(hidden + enc + n_static + 1, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GELU())
        self.out = nn.Conv2d(32, n_out, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, hist, static):
        # hist (B, L, H, W), static (B, S, H, W); H and W even
        B, L, H, W = hist.shape
        land = static[:, -1:]
        h = c = None
        for t in range(L):
            e = self.enc(torch.cat([hist[:, t:t + 1], land], 1))
            z = self.down(torch.cat([e, static], 1))
            if h is None:
                h = torch.zeros_like(z)
                c = torch.zeros_like(z)
            h, c = self.cell(z, h, c)
        u = self.up(h)
        d = self.dec(torch.cat([u, e, static, hist[:, -1:]], 1))
        return self.out(d)


def build(kind, lookback, n_out):
    if kind == "lstm":
        return PixelLSTM(n_out=n_out)
    if kind == "cnn":
        return UNetCNN(lookback, n_out=n_out)
    if kind == "convlstm":
        return ConvLSTMNet(n_out=n_out)
    raise ValueError(kind)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def summary(model, inputs, title=None):
    """Layer-by-layer table (name, type, output shape, parameters) from one forward pass.
    Modules called repeatedly (the ConvLSTM cell runs once per day) are listed once."""
    rows, seen, hooks = [], {}, []

    def hook(name):
        def f(mod, inp, out):
            o = out[0] if isinstance(out, (tuple, list)) else out
            shape = tuple(o.shape) if torch.is_tensor(o) else ""
            if name in seen:
                seen[name] += 1
                return
            seen[name] = 1
            rows.append([name, mod.__class__.__name__, shape,
                         sum(p.numel() for p in mod.parameters(recurse=False))])
        return f

    for name, mod in model.named_modules():
        if name and len(list(mod.children())) == 0:
            hooks.append(mod.register_forward_hook(hook(name)))
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model(*[x.to(dev) for x in inputs])
    model.train(was_training)
    for h in hooks:
        h.remove()

    w = [max(len(str(r[i])) for r in rows + [["Layer", "Type", "Output shape", "Params"]]) for i in range(3)]
    line = "-" * (w[0] + w[1] + w[2] + 22)
    txt = [title or model.__class__.__name__, line,
           f"{'Layer':<{w[0]}}  {'Type':<{w[1]}}  {'Output shape':<{w[2]}}  {'Params':>12}", line]
    for name, typ, shape, p in rows:
        rep = f"  (x{seen[name]})" if seen[name] > 1 else ""
        txt.append(f"{name:<{w[0]}}  {typ:<{w[1]}}  {str(shape):<{w[2]}}  {p:>12,}{rep}")
    txt += [line,
            "Inputs : " + ", ".join(str(tuple(x.shape)) for x in inputs),
            f"Output : {tuple(out.shape)}  (scaled change for each lead time)",
            f"Trainable parameters: {n_params(model):,}", line]
    return "\n".join(txt)
