import torch
import torch.nn.functional as F
from torch.nn import Linear, ReLU, Sequential
from torch_geometric.nn import AttentiveFP, GINEConv, GraphConv, NNConv, global_mean_pool


class GraphConvModel(torch.nn.Module):
    def __init__(
        self,
        num_node_features,
        num_global_features,
        hidden_channels,
        num_classes,
        dropout,
    ):
        super().__init__()

        self.conv1 = GraphConv(num_node_features, hidden_channels)
        self.conv2 = GraphConv(hidden_channels, hidden_channels)
        self.conv3 = GraphConv(hidden_channels, hidden_channels)

        self.lin1 = Linear(hidden_channels + num_global_features, hidden_channels)
        self.lin2 = Linear(hidden_channels, num_classes)

        self.dropout = dropout

    def forward(self, data):
        x = self.conv1(data.x, data.edge_index).relu()
        x = self.conv2(x, data.edge_index).relu()
        x = self.conv3(x, data.edge_index).relu()

        x = global_mean_pool(x, data.batch)
        x = torch.cat([x, data.global_x], dim=1)

        x = self.lin1(x).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin2(x)


class GINEModel(torch.nn.Module):
    def __init__(
        self,
        num_node_features,
        num_edge_features,
        num_global_features,
        hidden_channels,
        num_classes,
        dropout,
    ):
        super().__init__()

        self.node_encoder = Linear(num_node_features, hidden_channels)

        self.conv1 = GINEConv(self._mlp(hidden_channels), edge_dim=num_edge_features)
        self.conv2 = GINEConv(self._mlp(hidden_channels), edge_dim=num_edge_features)
        self.conv3 = GINEConv(self._mlp(hidden_channels), edge_dim=num_edge_features)

        self.lin1 = Linear(hidden_channels + num_global_features, hidden_channels)
        self.lin2 = Linear(hidden_channels, num_classes)

        self.dropout = dropout

    @staticmethod
    def _mlp(hidden_channels):
        return Sequential(
            Linear(hidden_channels, hidden_channels),
            ReLU(),
            Linear(hidden_channels, hidden_channels),
        )

    def forward(self, data):
        x = self.node_encoder(data.x)

        x = self.conv1(x, data.edge_index, data.edge_attr).relu()
        x = self.conv2(x, data.edge_index, data.edge_attr).relu()
        x = self.conv3(x, data.edge_index, data.edge_attr).relu()

        x = global_mean_pool(x, data.batch)
        x = torch.cat([x, data.global_x], dim=1)

        x = self.lin1(x).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin2(x)


class NNConvModel(torch.nn.Module):
    def __init__(
        self,
        num_node_features,
        num_edge_features,
        num_global_features,
        hidden_channels,
        num_classes,
        dropout,
    ):
        super().__init__()

        self.node_encoder = Linear(num_node_features, hidden_channels)

        self.conv1 = NNConv(
            hidden_channels,
            hidden_channels,
            self._edge_network(num_edge_features, hidden_channels),
            aggr="mean",
        )
        self.conv2 = NNConv(
            hidden_channels,
            hidden_channels,
            self._edge_network(num_edge_features, hidden_channels),
            aggr="mean",
        )

        self.lin1 = Linear(hidden_channels + num_global_features, hidden_channels)
        self.lin2 = Linear(hidden_channels, num_classes)

        self.dropout = dropout

    @staticmethod
    def _edge_network(num_edge_features, hidden_channels):
        return Sequential(
            Linear(num_edge_features, hidden_channels),
            ReLU(),
            Linear(hidden_channels, hidden_channels * hidden_channels),
        )

    def forward(self, data):
        x = self.node_encoder(data.x)

        x = self.conv1(x, data.edge_index, data.edge_attr).relu()
        x = self.conv2(x, data.edge_index, data.edge_attr).relu()

        x = global_mean_pool(x, data.batch)
        x = torch.cat([x, data.global_x], dim=1)

        x = self.lin1(x).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin2(x)


class AttentiveFPModel(torch.nn.Module):
    def __init__(
        self,
        num_node_features,
        num_edge_features,
        num_global_features,
        hidden_channels,
        num_classes,
        dropout,
        num_layers=2,
        num_timesteps=2,
    ):
        super().__init__()

        self.attentive_fp = AttentiveFP(
            in_channels=num_node_features,
            hidden_channels=hidden_channels,
            out_channels=hidden_channels,
            edge_dim=num_edge_features,
            num_layers=num_layers,
            num_timesteps=num_timesteps,
            dropout=dropout,
        )

        self.lin1 = Linear(hidden_channels + num_global_features, hidden_channels)
        self.lin2 = Linear(hidden_channels, num_classes)

        self.dropout = dropout

    def forward(self, data):
        x = self.attentive_fp(
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch,
        )

        x = torch.cat([x, data.global_x], dim=1)

        x = self.lin1(x).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin2(x)


def build_model_from_config(
    config,
    num_node_features,
    num_edge_features,
    num_global_features,
    num_classes,
):
    model_name = config["model_name"]

    if model_name == "GraphConv":
        return GraphConvModel(
            num_node_features=num_node_features,
            num_global_features=num_global_features,
            hidden_channels=config["hidden_channels"],
            num_classes=num_classes,
            dropout=config["dropout"],
        )

    if model_name == "GINE":
        return GINEModel(
            num_node_features=num_node_features,
            num_edge_features=num_edge_features,
            num_global_features=num_global_features,
            hidden_channels=config["hidden_channels"],
            num_classes=num_classes,
            dropout=config["dropout"],
        )

    if model_name == "NNConv":
        return NNConvModel(
            num_node_features=num_node_features,
            num_edge_features=num_edge_features,
            num_global_features=num_global_features,
            hidden_channels=config["hidden_channels"],
            num_classes=num_classes,
            dropout=config["dropout"],
        )

    if model_name == "AttentiveFP":
        return AttentiveFPModel(
            num_node_features=num_node_features,
            num_edge_features=num_edge_features,
            num_global_features=num_global_features,
            hidden_channels=config["hidden_channels"],
            num_classes=num_classes,
            dropout=config["dropout"],
            num_layers=config.get("num_layers", 2),
            num_timesteps=config.get("num_timesteps", 2),
        )

    raise ValueError(f"Unknown model_name: {model_name}")
