"""Optional CPU molecular networks. Imported only for an explicitly selected model."""

import hashlib
import io
import math

from rdkit import Chem

try:
    import torch
    import torch_geometric
    from torch import nn
    from torch.nn import functional as F
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    from torch_geometric.nn import NNConv, SchNet, Set2Set
except (ImportError, OSError) as exc:
    raise RuntimeError(
        "Neural models require torch/torch_geometric. Run uv sync --extra nn"
    ) from exc

from .conformers import POLICY_HASH, conformer


def _graph(smiles, kind):
    if kind == "schnet":
        conf = conformer(smiles)
        return Data(
            z=torch.tensor(conf.z),
            pos=torch.tensor(conf.pos, dtype=torch.float32),
            num_nodes=len(conf.z),
        )
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid MPNN input graph")
    atoms = [
        [
            a.GetAtomicNum() / 100,
            a.GetTotalDegree() / 6,
            a.GetFormalCharge(),
            float(a.GetIsAromatic()),
            a.GetTotalNumHs() / 4,
            int(a.GetChiralTag()),
        ]
        for a in mol.GetAtoms()
    ]
    edges, attrs = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([(i, j), (j, i)])
        attrs.extend(
            [
                [
                    bond.GetBondTypeAsDouble(),
                    float(bond.GetIsConjugated()),
                    float(bond.IsInRing()),
                    int(bond.GetStereo()),
                ]
            ]
            * 2
        )
    return Data(
        x=torch.tensor(atoms, dtype=torch.float32),
        edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        edge_attr=torch.tensor(attrs, dtype=torch.float32).reshape(-1, 4),
    )


class EvidentialMPNN(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.embed = nn.Linear(6, width)
        edge_net = nn.Sequential(
            nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width**2)
        )
        self.conv = NNConv(width, width, edge_net, aggr="mean")
        self.readout = Set2Set(width, processing_steps=3)
        self.head = nn.Linear(2 * width, 4)

    def forward(self, batch):
        h = self.embed(batch.x)
        for _ in range(3):
            h = h + F.silu(self.conv(h, batch.edge_index, batch.edge_attr))
        gamma, v, a, b = self.head(self.readout(h, batch.batch)).unbind(-1)
        return (
            gamma,
            F.softplus(v) + 1e-5,
            1.00001 + F.softplus(a),
            F.softplus(b) + 1e-5,
        )


def _nig_loss(output, target):
    gamma, nu, alpha, beta = output
    error = target - gamma
    omega = 2 * beta * (1 + nu)
    nll = (
        0.5 * (math.log(math.pi) - nu.log())
        - alpha * omega.log()
        + (alpha + 0.5) * (nu * error.square() + omega).log()
        + torch.lgamma(alpha)
        - torch.lgamma(alpha + 0.5)
    )
    return (nll + 0.01 * error.abs() * (2 * nu + alpha)).mean()


def _radius_graph(pos, batch):
    # Compute distances per molecule, preventing cross-molecule edges and avoiding
    # optional compiled neighbor-search packages for these small input graphs.
    edges, weights = [], []
    for group in batch.unique():
        idx = (batch == group).nonzero().flatten()
        distances = torch.cdist(pos[idx], pos[idx])
        i, j = ((distances < 5) & ~torch.eye(len(idx), dtype=torch.bool)).nonzero(
            as_tuple=True
        )
        edges.append(torch.stack((idx[i], idx[j])))
        weights.append(distances[i, j])
    return torch.cat(edges, dim=1), torch.cat(weights)


class GraphDataset:
    def __init__(self, smiles, kind, targets):
        self.smiles, self.kind, self.targets = smiles, kind, targets

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, i):
        graph = _graph(self.smiles[i], self.kind)
        if self.targets is not None:
            graph.y = torch.tensor([self.targets[i]], dtype=torch.float32)
        return graph


class NeuralRegressor:
    def __init__(self, kind, config, seed):
        self.kind, self.seed = kind, seed
        self.threads = config["resources"]["threads"]
        self.epochs = config["models"]["nn_epochs"]
        self.batch_size = config["models"]["nn_batch_size"]
        self.versions = (torch.__version__, torch_geometric.__version__, POLICY_HASH)

    def _build(self):
        torch.set_num_threads(self.threads)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        if self.kind == "schnet":
            return SchNet(
                hidden_channels=32,
                num_filters=32,
                num_interactions=3,
                num_gaussians=32,
                cutoff=5.0,
                interaction_graph=_radius_graph,
            )
        return EvidentialMPNN()

    def _forward(self, batch):
        if self.kind == "schnet":
            return self.net(batch.z, batch.pos, batch.batch).reshape(-1)
        return self.net(batch)

    def fit(self, smiles, targets):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.net = self._build()
            optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)
            loader = DataLoader(
                GraphDataset(smiles, self.kind, targets),
                batch_size=self.batch_size,
                shuffle=True,
                generator=torch.Generator().manual_seed(self.seed),
            )
            for _ in range(self.epochs):
                for batch in loader:
                    optimizer.zero_grad()
                    output = self._forward(batch)
                    loss = (
                        _nig_loss(output, batch.y)
                        if self.kind == "evidential_mpnn"
                        else F.mse_loss(output, batch.y)
                    )
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite neural training loss")
                    loss.backward()
                    optimizer.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, smiles, return_std=False):
        means, stds = [], []
        for batch in DataLoader(
            GraphDataset(smiles, self.kind, None), batch_size=self.batch_size
        ):
            output = self._forward(batch)
            if self.kind == "evidential_mpnn":
                mean, nu, alpha, beta = output
                if return_std:
                    stds.append(torch.sqrt(beta / (nu * (alpha - 1))))
            else:
                mean = output
            means.append(mean)
        mean = torch.cat(means).numpy()
        return (mean, torch.cat(stds).numpy()) if return_std else mean

    def __getstate__(self):
        state = vars(self).copy()
        buffer = io.BytesIO()
        torch.save(state.pop("net").state_dict(), buffer)
        weights = buffer.getvalue()
        return dict(state, weights=weights, sha256=hashlib.sha256(weights).hexdigest())

    def __setstate__(self, state):
        weights = state.pop("weights")
        if hashlib.sha256(weights).hexdigest() != state.pop("sha256"):
            raise ValueError("Neural state_dict hash mismatch")
        self.__dict__.update(state)
        if self.versions != (
            torch.__version__,
            torch_geometric.__version__,
            POLICY_HASH,
        ):
            raise ValueError("Neural checkpoint environment mismatch")
        with torch.random.fork_rng(devices=[]):
            self.net = self._build()
        self.net.load_state_dict(
            torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
        )
        self.net.eval()
