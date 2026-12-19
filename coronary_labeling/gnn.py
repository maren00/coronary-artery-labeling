"""GraphSAGE node classifier on centerline trees."""

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv

from .graph import build_mst
from .preprocessing import COORDINATES


class GraphSAGE(torch.nn.Module):
    """Two SAGE convolutions with a ReLU in between."""

    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, data):
        x = F.relu(self.conv1(data.x, data.edge_index))
        return self.conv2(x, data.edge_index)


def case_to_graph(df, label_map):
    """Turn one centerline table into a graph with raw coordinates as features.

    Each tree edge is stored in one direction only, as in the reported
    experiments, so messages flow along a single direction of every edge.
    """
    coords = df[COORDINATES].to_numpy(dtype=float)
    edges = list(build_mst(coords).edges)
    return Data(
        x=torch.tensor(coords, dtype=torch.float),
        edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous(),
        y=torch.tensor([label_map[v] for v in df["label"]], dtype=torch.long),
    )


def evaluate(model, graphs, device="cpu"):
    """Return ``(mean loss, node accuracy, true classes, predicted classes)``."""
    model.eval()
    loss, truth, predicted = 0.0, [], []
    with torch.no_grad():
        for graph in DataLoader(graphs, batch_size=1):
            graph = graph.to(device)
            scores = model(graph)
            loss += F.cross_entropy(scores, graph.y).item()
            truth.append(graph.y.cpu())
            predicted.append(scores.argmax(dim=1).cpu())
    truth, predicted = torch.cat(truth), torch.cat(predicted)
    accuracy = (truth == predicted).float().mean().item()
    return loss / len(graphs), accuracy, truth.numpy(), predicted.numpy()


def train_graphsage(train_graphs, test_graphs, num_classes, epochs=600,
                    hidden_channels=32, learning_rate=0.005, device="cpu"):
    """Train with Adam and cross-entropy, one tree per step.

    Returns the model after the last epoch and the per-epoch history. No epoch is
    selected on the test set.
    """
    model = GraphSAGE(len(COORDINATES), hidden_channels, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loader = DataLoader(train_graphs, batch_size=1, shuffle=True)

    history = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for graph in loader:
            graph = graph.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(graph), graph.y)
            loss.backward()
            optimizer.step()
            total += loss.item()
        test_loss, test_accuracy, _, _ = evaluate(model, test_graphs, device)
        history.append({
            "train_loss": total / len(loader),
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
        })
    return model, history
