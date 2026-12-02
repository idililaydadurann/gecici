import json
import random
import copy
import os
from pathlib import Path
from collections import defaultdict


def perturb_and_save(input_dir, output_dir, drop_rate=0.1, num_perturbations=100, seed=32):
    random.seed(seed)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for filename in sorted(os.listdir(input_dir)):
        if filename.endswith(".json"):
            file_path = os.path.join(input_dir, filename)
            base_name = filename.replace(".json", "")
            with open(file_path, 'r') as f:
                original_graph = json.load(f)
            if 'edges' in original_graph:
                edges = original_graph['edges']
                num_to_keep = int(len(edges) * (1 - drop_rate))
                for i in range(1, num_perturbations + 1):
                    perturbed_graph = copy.deepcopy(original_graph)
                    if 'id' in perturbed_graph:
                        perturbed_graph['id'] = f"{perturbed_graph['id']}_{i}"
                    perturbed_graph['edges'] = random.sample(edges, num_to_keep)
                    perturbed_filename = f"{base_name}_{i}.json"
                    perturbed_output_path = os.path.join(output_dir, perturbed_filename)
                    with open(perturbed_output_path, 'w') as f:
                        json.dump(perturbed_graph, f, indent=4)

input_directory = '/InfoGraph-master/rwr_graph_patient_perm'
output_directory = '/InfoGraph-master/rwr_graph_patient_perm_distorted_100'

perturb_and_save(
    input_dir=input_directory, 
    output_dir=output_directory, 
    drop_rate=0.1, 
    num_perturbations=100, 
    seed=32)

source = Path("/InfoGraph-master/rwr_graph_patient_perm_distorted_100")
validation_dir = Path("/InfoGraph-master/validation_split")
test_dir = Path("/InfoGraph-master/test_split")

validation_dir.mkdir(parents=True, exist_ok=True)
test_dir.mkdir(parents=True, exist_ok=True)

rng = random.Random(32)
groups = defaultdict(list)
for path in source.glob("*.json"):
    tumor_id, distortion_id = path.stem.rsplit("_", 1)
    groups[tumor_id].append((int(distortion_id), path))
for tumor_id in sorted(groups):
    files = sorted(groups[tumor_id], key=lambda x: x[0])
    rng.shuffle(files)

    val_files = files[:30]
    test_files = files[30:]

    for _, src in val_files:
        (validation_dir / src.name).symlink_to(src.resolve())

    for _, src in test_files:
        (test_dir / src.name).symlink_to(src.resolve())



