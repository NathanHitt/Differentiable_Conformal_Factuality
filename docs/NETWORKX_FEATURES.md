# NetworkX Graph Features for Claim Retention

## Overview

This document describes the NetworkX-based graph features added to the MATH dataset for use in claim retention boosting procedures.

## Features Added

Each claim in the dataset now has 10 additional features with the `nx_` prefix:

| Feature Name | Description | Expected Correlation |
|--------------|-------------|---------------------|
| `nx_in_degree` | Number of claims that depend on this one | Higher for foundational claims |
| `nx_out_degree` | Number of claims this one depends on | Higher for derived claims |
| `nx_pagerank` | Importance score based on graph structure | Higher for central claims |
| `nx_betweenness` | How often node appears on shortest paths | Higher for bridging claims |
| `nx_closeness` | Average distance to all other nodes | Higher for well-connected claims |
| `nx_clustering` | How connected the node's neighbors are | Higher for claims in dense subgraphs |
| `nx_is_source` | Binary: Whether node has no dependencies | 1 for leaf nodes (axioms) |
| `nx_is_sink` | Binary: Whether node has no dependents | 1 for root nodes (conclusions) |
| `nx_reachability` | Number of nodes reachable from this node | Higher for upstream claims |
| `nx_depth_from_sources` | Minimum distance from any source node | Higher for deeply derived claims |

## Correlation with Manual Annotations

Average correlation with ground truth labels (whether claims appear in valid vs invalid reasoning chains):

| Feature | Correlation | Interpretation |
|---------|-------------|----------------|
| `nx_is_sink` | +0.0752 | Sink nodes (conclusions) slightly more likely retained |
| `nx_reachability` | +0.0711 | Claims that reach more others slightly favored |
| `nx_out_degree` | +0.0638 | Claims with dependencies slightly favored |
| `nx_in_degree` | -0.0667 | Claims with many dependents slightly disfavored |
| `nx_closeness` | -0.0660 | Centrally located claims slightly disfavored |
| `nx_pagerank` | -0.0615 | High PageRank claims slightly disfavored |
| `nx_is_source` | -0.0505 | Source nodes (axioms) slightly disfavored |
| `nx_betweenness` | -0.0179 | Bridge nodes slightly disfavored |
| `nx_clustering` | 0.0000 | No correlation (most graphs not densely connected) |
| `nx_depth_from_sources` | 0.0000 | No correlation (depth uniformly distributed) |

**Note:** Correlations are modest (|r| < 0.1), which is expected. These features provide structural signals but aren't deterministic of correctness. They're designed to be combined with other features in a boosting procedure.

## Generated Files

- **Dataset:** `data/MATH_generated_annotations_with_nx_features.json`
  - 202 examples, each claim now has 37 total features (27 original + 10 NetworkX)

- **Statistics:** `data/MATH_generated_annotations_with_nx_features_feature_stats.json`
  - Mean, std, min, max correlation statistics for each feature

## Usage

### Regenerate Features

```bash
python3.10 scripts/add_networkx_features.py \
  --input data/MATH_generated_annotations.json \
  --output data/MATH_generated_annotations_with_nx_features.json
```

### Load Dataset with Features

```python
import json
from pathlib import Path

data_path = Path('data/MATH_generated_annotations_with_nx_features.json')
with open(data_path, 'r') as f:
    data = json.load(f)

# Access features for first claim
example = data['data'][0]
first_claim = example['claims'][0]

print(f"In-degree: {first_claim['nx_in_degree']}")
print(f"Out-degree: {first_claim['nx_out_degree']}")
print(f"PageRank: {first_claim['nx_pagerank']}")
# ... etc
```

### Use in Training

When using with the dataset loader, these features will be available in the feature matrix alongside the original features.

## Graph Convention

The dependency graph uses **child-to-parent** adjacency convention:
- `adj[i][j] = 1` means claim `i` is a child of claim `j` (i depends on j)
- Edges in NetworkX graph go from parent to child: `j -> i`

## Implementation Details

Features are computed using NetworkX's built-in algorithms:
- `nx.in_degree()`, `nx.out_degree()` for degree features
- `nx.pagerank()` for importance scoring
- `nx.betweenness_centrality()`, `nx.closeness_centrality()` for centrality measures
- `nx.clustering()` for local connectivity
- `nx.descendants()` for reachability analysis
- `nx.shortest_path_length()` for distance metrics

All features are computed per-example on the example's dependency graph structure.
