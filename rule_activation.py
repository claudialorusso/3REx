import pandas as pd
import numpy as np
"""
3REx extension for Hu's logicNN rule's distillation compatibility.
By simply passing the tabular training table and the extracted rules,
it permits to compute a binary activation matrix (rows = data rows, cols = rules)
that states whether:
- 1 the rule activates for the data row
- 0 the rule does not activate for the data row
"""

def read_rule_features(features_path, columns, feature_names=None):
    suffix = features_path.suffix.lower()

    if suffix == ".parquet":
        return pd.read_parquet(features_path, columns=columns)
    if suffix == ".csv":
        return pd.read_csv(features_path, usecols=columns, float_precision="round_trip")
    if suffix != ".npy":
        raise ValueError("--data supports .parquet, .csv and .npy.")

    if feature_names is None:
        raise ValueError("--data .npy requires ordered column names in --features.")

    matrix = np.load(features_path, mmap_mode="r", allow_pickle=False)
    if matrix.ndim != 2 or matrix.dtype.kind not in "biuf":
        raise ValueError("--data .npy must be a real numeric 2 dimension matrix.")
    if matrix.shape[1] != len(feature_names):
        raise ValueError("--features must contain one name per NPY column.")

    positions = {name: index for index, name in enumerate(feature_names)}
    if len(positions) != len(feature_names):
        raise ValueError("--features contains duplicate names.")
    missing = set(columns) - positions.keys()
    if missing:
        raise ValueError(f"Missing NPY feature names: {sorted(missing)}")

    return pd.DataFrame(matrix[:, [positions[name] for name in columns]], columns=columns)

def compute_rule_matrix(rules, features, id_field):
    """
    Returns the activation matrix where each row is a data row and each column a rule.
    A cell is = 1 if the rule activates for the data row, 0 otherwise.
    :param rules:
    :param features:
    :param id_field:
    :return:
    """
    masks = {}

    for rule in rules:
        rule_id = rule[id_field]
        if rule_id in masks:
            raise ValueError(f"Duplicate {id_field}: {rule_id}")
        masks[rule_id] = compute_rule_mask(rule, features)

    return pd.DataFrame(masks, index=features.index)


def compute_rule_mask(rule, features):
    """
    Given a rule, returns a binary column stating whether the rule activates for a certain data row
    :param rule: json file containing conditions
    :param features: data row features
    :return: binary column
    """
    mask = pd.Series(True, index=features.index)

    for condition in rule["conditions"]:
        values = features[condition["feature_name"]] #contains the values of the feature for each data row
        operator = condition["operator"]
        missing = values.isna()

        if operator == "IS MISSING":
            matches = missing
        elif operator == "IS NOT MISSING":
            matches = ~missing
        elif operator in ("<=", ">"):
            threshold = condition["threshold"]
            if operator == "<=":
                matches = values <= threshold
            else:
                matches = values > threshold

            matches = matches.fillna(False)
            if condition["accepts_missing"] is True:
                matches = matches | missing
        else:
            raise ValueError(f"Unsupported operator: {operator}")

        mask &= matches

    return mask

def export_rule_activations(rules, features_path, output_path, feature_names=None):

    if not rules:
        raise ValueError("The rules file is empty.")

    id_field = "frequency_rank" if "frequency_rank" in rules[0] else "rule_id"

    columns = set()
    for rule in rules:
        for condition in rule["conditions"]:
            columns.add(condition["feature_name"])


    features = read_rule_features(features_path, sorted(columns), feature_names)
    activations = compute_rule_matrix(rules, features, id_field)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        activations=activations.to_numpy(dtype=bool),
        rule_ids=activations.columns.to_numpy(dtype=int),
        rule_id_field=id_field
    )

    return activations

def compute_rule_statistics(activations, labels, rules, id_field, m_estimate_strength=100.0):
    """Compute per-rule counts and smoothed precision on the supplied labeled split."""
    if not np.isfinite(m_estimate_strength) or m_estimate_strength <= 0:
        raise ValueError("m_estimate_strength must be positive and finite.")
    if len(labels) != len(activations) or labels.isna().any() or not len(labels):
        raise ValueError("Expected one nonmissing label per activation row.")

    by_id = {rule[id_field]: rule for rule in rules}
    suggested = np.asarray([
        str(by_id[rule_id]["predicted_class_label"])
        for rule_id in activations.columns
    ])
    labels = labels.astype(str).to_numpy()

    n_rows = len(labels)
    n_rules = len(suggested)
    # compute each class frequency in the training
    frequencies = pd.Series(labels).value_counts(normalize=True)
    n_classes = max(2, len(set(suggested) | set(frequencies.index)))
    #this is the class priority: for each rule, retrives the frequence of the suggested class
    prior = frequencies.reindex(suggested, fill_value=0).to_numpy(dtype=float)
    n_active = np.zeros(n_rules, dtype=np.int64)
    n_correct = np.zeros(n_rules, dtype=np.int64)

    for start in range(0, n_rows, 1024):
        stop = min(start + 1024, n_rows)
        flags = activations.iloc[start:stop].to_numpy(dtype=bool)
        agrees = labels[start:stop, None] == suggested[None, :]

        n_active += flags.sum(axis=0)
        n_correct += (flags & agrees).sum(axis=0)

    precision = np.full(n_rules, np.nan) #if a rule does not activate, precision may be undefined
    np.divide(n_correct, n_active, out=precision, where=n_active != 0)
    laplace = (n_correct + 1.0) / (n_active + float(n_classes)) #adds up a virtual observation for each class
    # m_estimate is similar to laplace but adds up m virtual observation based on the frequency of the suggested class
    m_estimate = (n_correct + m_estimate_strength * prior) / (n_active + m_estimate_strength)
    return pd.DataFrame({
        id_field: activations.columns,
        "suggested_class": suggested,
        "n_rows": n_rows,
        "n_active": n_active,
        "n_correct": n_correct,
        "coverage": n_active / n_rows,
        "precision": precision,
        "support": n_correct / n_rows,
        "class_prior": prior,
        "laplace": laplace,
        "m_estimate": m_estimate,
        "m_estimate_strength": m_estimate_strength
    })