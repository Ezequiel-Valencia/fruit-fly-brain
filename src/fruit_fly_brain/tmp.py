"""
Train a connectome-constrained rate network (fly brain) with backprop through time.

Fixed from the connectome: which neurons connect, synapse counts, and synapse sign
(from the presynaptic neuron's neurotransmitter).
Learned: a positive gain on every synapse, plus per-neuron biases and time constants.

Run with a synthetic connectome:
    python train_fly.py
Run with FlyWire data (connections CSV from FlyWire Codex):
    python train_fly.py --connections connections.csv --max-neurons 3000

Requires PyTorch 2.1+, numpy, and pandas (for FlyWire data).
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# In flies, GABA and (usually) glutamate are inhibitory; acetylcholine is excitatory.
# Modulatory transmitters (DA, SER, OCT) are treated as excitatory here,
# which is a simplification.
INHIBITORY = {"GABA", "GLUT"}


# ---------------------------------------------------------------- connectome data
def dedupe_and_sort(n, pre, post, syn, sign):
    """Merge duplicate edges and sort by (post, pre) so the sparse matrix is coalesced."""
    key = post.astype(np.int64) * n + pre.astype(np.int64)
    uniq, inv = np.unique(key, return_inverse=True)
    syn_sum = np.bincount(inv, weights=syn).astype(np.float32)
    sign_u = np.zeros(len(uniq), np.float32)
    sign_u[inv] = sign
    return uniq % n, uniq // n, syn_sum, sign_u  # pre, post, syn, sign


def load_flywire(path, max_neurons, min_syn):
    """Load a FlyWire-style CSV with columns:
    pre_root_id, post_root_id, neuropil, syn_count, nt_type
    (check column names against the release you download)."""
    import pandas as pd

    df = pd.read_csv(path)
    # Rows are split by neuropil; sum them into one edge per neuron pair.
    df = df.groupby(["pre_root_id", "post_root_id"], as_index=False).agg(
        syn_count=("syn_count", "sum"), nt_type=("nt_type", "first")
    )
    df = df[df.syn_count >= min_syn]

    # Keep the most strongly connected neurons so the model fits in memory.
    strength = pd.concat([
        df.groupby("pre_root_id").syn_count.sum(),
        df.groupby("post_root_id").syn_count.sum(),
    ]).groupby(level=0).sum()
    keep = set(strength.nlargest(max_neurons).index)
    df = df[df.pre_root_id.isin(keep) & df.post_root_id.isin(keep)]

    ids = np.array(sorted(keep))
    index = {rid: i for i, rid in enumerate(ids)}
    pre = df.pre_root_id.map(index).to_numpy()
    post = df.post_root_id.map(index).to_numpy()
    syn = df.syn_count.to_numpy(dtype=np.float32)
    sign = np.where(df.nt_type.isin(INHIBITORY), -1.0, 1.0).astype(np.float32)
    return len(ids), *dedupe_and_sort(len(ids), pre, post, syn, sign)


def synthetic_connectome(n=2000, out_degree=20, frac_exc=0.8, seed=0):
    """Random sparse graph with fly-like properties, for testing without data."""
    rng = np.random.default_rng(seed)
    pre = np.repeat(np.arange(n), out_degree)
    post = rng.integers(0, n, size=pre.size)
    mask = pre != post
    pre, post = pre[mask], post[mask]
    syn = (rng.geometric(0.2, size=pre.size) + 4).astype(np.float32)
    neuron_sign = np.where(rng.random(n) < frac_exc, 1.0, -1.0).astype(np.float32)
    return n, *dedupe_and_sort(n, pre, post, syn, neuron_sign[pre])


# ---------------------------------------------------------------- model
class ConnectomeRNN(nn.Module):
    def __init__(self, n, pre, post, syn, sign, in_idx, out_idx, in_map, dt=0.2):
        super().__init__()
        self.n, self.dt = n, dt

        # Normalize each neuron's total input so the initial dynamics are stable.
        in_strength = np.zeros(n, np.float32)
        np.add.at(in_strength, post, syn)
        base = sign * syn / np.maximum(in_strength[post], 1.0)

        self.register_buffer("indices", torch.tensor(np.stack([post, pre]), dtype=torch.long))
        self.register_buffer("base", torch.tensor(base))
        self.register_buffer("in_idx", torch.tensor(in_idx, dtype=torch.long))
        self.register_buffer("out_idx", torch.tensor(out_idx, dtype=torch.long))
        self.register_buffer("in_map", torch.tensor(in_map))  # fixed "receptor" mapping

        # Learnable parameters. exp() keeps gains positive, so signs never flip.
        self.log_gain = nn.Parameter(torch.zeros(len(base)))   # per synapse
        self.log_scale = nn.Parameter(torch.tensor(0.0))       # global
        self.bias = nn.Parameter(torch.zeros(n))               # per neuron
        self.raw_tau = nn.Parameter(torch.zeros(n))            # per neuron

    def weight_matrix(self):
        values = self.base * torch.exp(self.log_gain + self.log_scale)
        return torch.sparse_coo_tensor(
            self.indices, values, (self.n, self.n), is_coalesced=True
        )

    @staticmethod
    def rate(v):
        return torch.tanh(F.relu(v))  # non-negative, saturating firing rate

    def forward(self, stim):
        """stim: (batch, T, channels) -> output-neuron rates (batch, T, n_out)"""
        B, T, _ = stim.shape
        W = self.weight_matrix()
        tau = 0.5 + F.softplus(self.raw_tau)  # always > dt, keeps Euler stable
        v = torch.zeros(B, self.n, device=stim.device)
        outputs = []
        for t in range(T):
            r = self.rate(v)
            recurrent = torch.sparse.mm(W, r.T).T
            drive = torch.zeros_like(v).index_add(1, self.in_idx, stim[:, t] @ self.in_map)
            v = v + self.dt * (-v + recurrent + self.bias + drive) / tau
            outputs.append(self.rate(v)[:, self.out_idx])
        return torch.stack(outputs, dim=1)


# ---------------------------------------------------------------- task
def make_batch(prototypes, batch, T, on, off, noise, device):
    """Each class is an 'odor': a noisy non-negative pattern over input channels,
    presented between time steps `on` and `off`."""
    n_classes, channels = prototypes.shape
    labels = torch.randint(0, n_classes, (batch,), device=device)
    pattern = prototypes[labels] + noise * torch.randn(batch, channels, device=device)
    stim = torch.zeros(batch, T, channels, device=device)
    stim[:, on:off] = pattern.clamp(min=0).unsqueeze(1)
    return stim, labels


def logits_from_rates(rates, n_classes, window, gain=20.0):
    """Output neurons are split into one group per class; the most active group wins."""
    late = rates[:, -window:].mean(dim=1)                    # (B, n_out)
    groups = late.view(late.shape[0], n_classes, -1).mean(-1)
    return gain * groups


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--connections", default=None, help="FlyWire connections CSV")
    p.add_argument("--max-neurons", type=int, default=3000)
    p.add_argument("--min-syn", type=int, default=5)
    p.add_argument("--n-in", type=int, default=100)
    p.add_argument("--out-per-class", type=int, default=10)
    p.add_argument("--classes", type=int, default=2)
    p.add_argument("--channels", type=int, default=20)
    p.add_argument("--T", type=int, default=40)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--reg", type=float, default=1e-3, help="pull gains toward connectome")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.connections:
        n, pre, post, syn, sign = load_flywire(args.connections, args.max_neurons, args.min_syn)
    else:
        n, pre, post, syn, sign = synthetic_connectome(seed=args.seed)
    print(f"{n} neurons, {len(syn)} connections, {(sign < 0).mean():.0%} inhibitory")

    # Choose sensory and output neurons. With real data, replace these random picks
    # with neurons chosen by cell type (e.g. olfactory projection neurons as inputs,
    # descending neurons as outputs), and make sure paths connect them.
    perm = rng.permutation(n)
    n_out = args.classes * args.out_per_class
    in_idx, out_idx = perm[: args.n_in], perm[args.n_in : args.n_in + n_out]
    in_map = (rng.random((args.channels, args.n_in)) *
              (rng.random((args.channels, args.n_in)) < 0.2)).astype(np.float32)

    model = ConnectomeRNN(n, pre, post, syn, sign, in_idx, out_idx, in_map).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    prototypes = torch.rand(args.classes, args.channels, device=device)
    on, off, window = 5, 25, 10

    for step in range(1, args.steps + 1):
        stim, labels = make_batch(prototypes, args.batch, args.T, on, off, 0.3, device)
        logits = logits_from_rates(model(stim), args.classes, window)
        task_loss = F.cross_entropy(logits, labels)
        loss = task_loss + args.reg * model.log_gain.pow(2).mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 50 == 0:
            acc = (logits.argmax(1) == labels).float().mean().item()
            drift = model.log_gain.abs().mean().item()
            print(f"step {step:4d}  loss {task_loss.item():.3f}  acc {acc:.2f}  "
                  f"mean |log gain| {drift:.3f}")

    with torch.no_grad():
        stim, labels = make_batch(prototypes, 256, args.T, on, off, 0.3, device)
        acc = (logits_from_rates(model(stim), args.classes, window).argmax(1) == labels)
        print(f"test accuracy: {acc.float().mean().item():.2%}")


if __name__ == "__main__":
    main()