import ast
import json
from collections import deque
import numpy as np


# makes dependency graph an array if not already
def to_valid_array(input_value):
    # Check if the input is already a list
    if isinstance(input_value, list):
        return input_value

    # If the input is a string, try to evaluate it to a Python object
    if isinstance(input_value, str):
        # Replace any newline characters to ensure it evaluates correctly
        input_value = input_value.replace("\n", "").replace("\\n", "")
        try:
            # Use ast.literal_eval to safely evaluate the string
            return ast.literal_eval(input_value)
        except (ValueError, SyntaxError):
            raise ValueError("Input string is not a valid Python literal.")

    # If the input is neither a list nor a string, raise an error
    raise TypeError("Input must be a string or a list.")


"""
node scoring method
"""


def get_ancestors(G, node):
    n = len(G)
    children = []

    for j in range(n):
        if (
            G[node][j] == 1
        ):  # There is an edge from node j to node (indicating j is a child of node)
            children.append(j)
    return children


def risk_score(
    question,
    top_sort,
    score_type: str,
    combine_with_graph_features: bool = False,
    mix_val: int = 0,
    beta: float = 0,
    *,
    debug: bool = False,
    scalar_noise_for_debug: float | None = None,
    C: float = 6.0,
):
    """
    Hard-pipeline risk computation:
      - baseline risk_i = C - claim[i][score_type]            (or C - mix with graph_risk_score)
      - descendant-median mixing with strength beta
      - (scalar noise is NOT added here in the original code; it's done downstream)
    Returns:
      node_risks: dict{i: risk_i_after_mixing}
    """
    # child->parent -> adjacency; same helper used by the original code
    G = to_valid_array(question["dep_graph"])

    # 1) collect raw scores from the chosen score_type
    raw_scores = {i: float(question["claims"][i][score_type]) for i in top_sort}

    # 2) compute baseline risks in the same way as the original
    if not combine_with_graph_features:
        baseline_risks = {i: C - raw_scores[i] for i in top_sort}
    else:
        # mixed score (score space) then convert to risk
        mixed_scores = {
            i: (1 - mix_val) * float(question["claims"][i][score_type])
               + mix_val * float(question["claims"][i]["graph_risk_score"])
            for i in top_sort
        }
        baseline_risks = {i: C - mixed_scores[i] for i in top_sort}

    node_risks = {}

    # 3) descendant-median mixing over the *baseline_risks*
    for i in top_sort:
        node_risks[i] = baseline_risks[i]
        # descendants: j s.t. G[j][i] == 1 (child->parent convention)
        descendants = [j for j in range(len(G)) if G[j][i] == 1]
        if descendants:
            desc_risks = [baseline_risks[j] for j in descendants]
            median_desc = sorted(desc_risks)[len(desc_risks) // 2]
            node_risks[i] = (1 - beta) * node_risks[i] + beta * median_desc

    if debug:
        print("\n=== DEBUG risk_score (hard) ===")
        print(f"score_type: {score_type} | beta: {beta} | C: {C} | combine_with_graph_features: {combine_with_graph_features}")
        # show raw scores in topological order
        print("Raw claim scores (score space):")
        for i in top_sort:
            print(f"  node {i}: {raw_scores[i]:.6f}")

        print("\nBaseline risks = C - score (before mixing):")
        for i in top_sort:
            print(f"  node {i}: {baseline_risks[i]:.6f}")

        print("\nDescendant-median mixing (using baseline_risks):")
        for i in top_sort:
            descendants = [j for j in range(len(G)) if G[j][i] == 1]
            if descendants:
                desc_risks = [baseline_risks[j] for j in descendants]
                median_desc = sorted(desc_risks)[len(desc_risks) // 2]
                print(f"  node {i}: desc={descendants} | desc_risks={['%.6f'%r for r in desc_risks]} | median={median_desc:.6f} | mixed={node_risks[i]:.6f}")
            else:
                print(f"  node {i}: desc=[] | mixed={node_risks[i]:.6f}")

        # Convert mixed risks back to "score space" (this is what the hard printout calls "Node scores after weighting")
        mixed_scores = {i: C - node_risks[i] for i in top_sort}
        print("\nImplied node scores after mixing (score space, BEFORE noise):")
        for i in top_sort:
            print(f"  node {i}: {mixed_scores[i]:.6f}")

        # If you pass the scalar noise the hard code later adds in score space,
        # we can show the exact thresholds the hard pipeline will use.
        if scalar_noise_for_debug is not None:
            noisy_scores = {i: mixed_scores[i] + float(scalar_noise_for_debug) for i in top_sort}
            t_list = sorted(noisy_scores[i] for i in top_sort)
            print(f"\nScalar noise provided for debug (score space): {scalar_noise_for_debug:+.6f}")
            print("Node scores (after mixing + noise) [score space]:")
            for i in top_sort:
                print(f"  node {i}: {noisy_scores[i]:.6f}")
            print("\nThreshold list (sorted unique, score space):")
            for t in sorted(set(t_list)):
                print(f"  {t:.6f}")

        print("=== END DEBUG risk_score ===\n")

    return node_risks


"""
def risk_score(question, top_sort, beta = 0):
    G = to_valid_array(question["dep_graph"])
    node_risks = {}
    for i in top_sort:
        node_risks[i] = 6 - 1 * float(question["claims"][i]["frequency-score"])
        parent_adjusted_risks = [min(0, node_risks[j]) for j in range(len(G)) if G[i][j] == 1]
        if parent_adjusted_risks:
            node_risks[i] += beta * max(parent_adjusted_risks)
    return node_risks
"""

"""
topological sort
"""


def topological_sort(adj_list):

    in_degree = {i: 0 for i in range(len(adj_list))}  # Initialize all in-degrees to 0

    # Compute in-degrees of all nodes
    for i in range(len(adj_list)):
        for j in range(len(adj_list[i])):
            if adj_list[i][j] == 1:
                in_degree[i] += 1

    # Initialize a queue and enqueue all nodes with in-degree 0
    queue = deque([node for node in in_degree if in_degree[node] == 0])

    top_order = []

    while queue:
        node = queue.popleft()
        top_order.append(node)

        # Reduce in-degree of adjacent nodes by 1
        for i in range(len(adj_list[node])):
            if adj_list[i][node] == 1:
                in_degree[i] -= 1
                if in_degree[i] == 0:
                    queue.append(i)

    return top_order


"""
i/p: annotated question w/ graph
o/p: list of (at most) n + 1 subgraphs, each w/ heuristic risk
"""



def simult_search(
    question,
    noise,
    ind=False,
    score_type="frequency-score",
    combine_w_graph_features: bool = False,
    beta=None,
    mix_val=0,
    debug: bool = False
):
    if not beta:
        beta = 0

    n = len(question["claims"])
    adj_list = to_valid_array(question["dep_graph"])
    if ind:
        adj_list = [[0 for _ in range(n)] for _ in range(n)]

    subgraphs = {}
    subgraphs[0] = [[], noise - 1000]

    top_order = topological_sort(adj_list)
    if len(top_order) < n:
        missing = set(range(n)) - set(top_order)
        top_order.extend(missing)

    if debug:
        print("\n=== ENHANCED DEBUG: simult_search function ===")
        print(f"Input parameters:")
        print(f"  n (num claims): {n}")
        print(f"  noise: {noise} (type: {type(noise)})")
        print(f"  score_type: {score_type}")
        print(f"  beta: {beta}")
        print(f"  top_order: {top_order}")
        
        # Check if noise is array-like
        if hasattr(noise, '__len__') and not isinstance(noise, str):
            print(f"  noise is array-like with length: {len(noise)}")
            print(f"  noise values: {list(noise) if hasattr(noise, '__iter__') else noise}")
        else:
            print(f"  noise is scalar: {noise}")

    # Get risks from risk_score function
    node_risks = risk_score(
        question,
        top_order,
        score_type=score_type,
        combine_with_graph_features=combine_w_graph_features,
        mix_val=mix_val,
        beta=beta,
        debug=debug
    )
    
    if debug:
        print(f"\n=== STEP-BY-STEP TRANSFORMATION ===")
        print(f"1. Raw output from risk_score() function:")
        print(f"   Type: {type(node_risks)}")
        if isinstance(node_risks, dict):
            print("   Dictionary format (node_id: risk_value):")
            for node_id in top_order:  # Show in topological order
                print(f"     node {node_id}: {node_risks[node_id]:.6f}")
        else:
            print(f"   List format: {node_risks}")
        
        # Convert dict to list if needed (matching the list comprehension behavior)
        if isinstance(node_risks, dict):
            node_risks_list = [node_risks[i] for i in range(n)]
            print(f"\n2. Converted to list format (indexed 0 to {n-1}):")
            for i, risk in enumerate(node_risks_list):
                print(f"     index {i}: {risk:.6f}")
        else:
            node_risks_list = node_risks
            print(f"\n2. Already in list format")
    
    # This is the problematic line - let's debug it carefully
    if debug:
        print(f"\n3. About to add noise...")
        print(f"   node_risks type: {type(node_risks)}")
        print(f"   noise type: {type(noise)}")
        
        if isinstance(node_risks, dict):
            print("   Converting dict to list for noise addition...")
            pre_noise_list = [node_risks[i] for i in range(n)]
        else:
            pre_noise_list = node_risks
            
        print(f"   pre_noise_list: {pre_noise_list}")

    # The actual transformation (this might be where the bug is)
    if isinstance(node_risks, dict):
        # Convert dict to list first
        node_scores = [node_risks[s] + noise for s in range(n)]
    else:
        node_scores = [s + noise for s in node_risks]
    
    if debug:
        print(f"\n4. After adding noise:")
        print(f"   node_scores type: {type(node_scores)}")
        print(f"   node_scores: {node_scores}")
        
        print(f"\n5. Detailed before/after comparison:")
        for i in range(n):
            if isinstance(node_risks, dict):
                before = node_risks[i]
            else:
                before = node_risks[i]
            after = node_scores[i]
            diff = after - before
            print(f"     node {i}: {before:.6f} + {diff:.6f} = {after:.6f}")

    # thresholds = unique risks where subgraph can change
    threshes = sorted(set(node_scores))

    if debug:
        print(f"\n6. Unique thresholds (should match number of unique values):")
        print(f"   Number of unique values: {len(threshes)}")
        print(f"   Thresholds: {threshes}")

    k = 1
    for thresh in threshes:
        candidates = [i for i in range(n) if node_scores[i] <= thresh]
        order_index = {node: i for i, node in enumerate(top_order)}
        candidates.sort(key=order_index.get)

        included = []
        while candidates:
            node = candidates.pop(0)
            ancestors = [i for i in range(len(adj_list)) if adj_list[node][i] == 1]
            if all(a in included for a in ancestors):
                included.append(node)

        subgraphs[k] = [included, thresh + noise]
        k += 1

    if debug:
        print("\n=== FINAL DEBUG OUTPUT (original format) ===")
        
        # Node scores with claim indices
        print("\nNode scores (after weighting + noise):")
        for idx, score in enumerate(node_scores):
            if idx < len(question["claims"]):
                claim_text = question["claims"][idx]["subclaim"]
                print(f"  Claim {idx}: final_score={score:.4f}")
            else:
                print(f"  Claim {idx}: final_score={score:.4f} (no claim text)")

        # Thresholds
        print("\nThreshold list (with noise):")
        for t in threshes:
            print(f"  {t:.4f}")

        # Subgraphs
        print("\nSubgraphs:")
        for k, (included, score) in subgraphs.items():
            print(f"  Subgraph {k}: nodes={included}, score={score:.4f}")

        print("=== END ENHANCED DEBUG ===\n")

    return subgraphs



if __name__ == "__main__":
    file_path = "data/MATH_annotated.json"

    with open(file_path, "r") as file:
        try:
            # Parse the JSON content
            data = json.load(file)
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON: {e}")

    questions = data.get("data", [])

    question = questions[0]

    beta = 0.2

    top_sort = topological_sort(question["dep_graph"])

    print(risk_score(question, top_sort, beta=beta))
