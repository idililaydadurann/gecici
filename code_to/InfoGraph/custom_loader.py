import os
import json
import hashlib

import torch
import numpy as np

from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.utils import to_undirected


class MyGraphDataset(InMemoryDataset):
    def __init__(
        self,
        root,
        graph_dir,
        embedding_dim=32,
        transform=None,
        pre_transform=None
    ):
        self.graph_dir = graph_dir
        self.embedding_dim = embedding_dim
        self.node_id_to_vec = {}

        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        return ["data.pt"]

    def get_node_vector(self, node_id):
        if node_id not in self.node_id_to_vec:
            digest = hashlib.sha256(node_id.encode("utf-8")).digest()
            entropy = np.frombuffer(digest, dtype=np.uint32).tolist()
            seed_sequence = np.random.SeedSequence(entropy)
            rng = np.random.default_rng(seed_sequence)

            self.node_id_to_vec[node_id] = rng.standard_normal(
                self.embedding_dim
            ).astype(np.float32)

        return self.node_id_to_vec[node_id]

    def process(self):
        data_list = []

        files = sorted(
            f for f in os.listdir(self.graph_dir)
            if f.endswith(".json")
        )

        if not files:
            raise RuntimeError(f"No JSON files found in {self.graph_dir}")

        for i, filename in enumerate(files):
            filepath = os.path.join(self.graph_dir, filename)

            with open(filepath, "r") as f:
                json_data = json.load(f)

            node_ids = [node["id"] for node in json_data["nodes"]]
            node_map = {
                node_id: idx
                for idx, node_id in enumerate(node_ids)
            }

            x_list = []

            for node in json_data["nodes"]:
                node_vec = self.get_node_vector(node["id"])

                is_initial = (
                    1.0
                    if node["is_initial"] == "initial node"
                    else 0.0)

                combined_feat = np.concatenate([node_vec, np.array([is_initial], dtype=np.float32)])
                x_list.append(combined_feat)

            x = torch.tensor(np.asarray(x_list),dtype=torch.float32)
            edges = []
            for source, target in json_data["edges"]:
                if source in node_map and target in node_map:
                    edges.append([node_map[source], node_map[target]])

            if edges:
                edge_index = torch.tensor(edges,dtype=torch.long).t().contiguous()
                edge_index = to_undirected(edge_index)

            else:
                edge_index = torch.empty((2, 0),dtype=torch.long)
            data = Data(x=x,edge_index=edge_index)
            data.y = torch.tensor([0], dtype=torch.long)
            data.sample_id = filename[:-5]
            data_list.append(data)

            if (i + 1) % 1000 == 0:
                print(f"  processed {i + 1}/{len(files)}")

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
