import math

"""
By default, rules respect the commutative property (A and B == B and A, A or B == B or A).
The current module makes sure other properties are respected as well:
- idempotence (A and A == A, A or A == A): recognizes identical conditions, using threshold implications. e.g. feat1 > 2 , feat1>5 ----> feat1>5
- associativity: (A and B) and C == A and (B and C), (same with or)
- Absorption Law/threshold implication: A > 2 and A > 5 is absorbed by A > 5
- Mutually exclusive conditions/Empty range: Disjunct sets A > 5 and A <=5 asks to find a number A that is > and <= 5 simultaneously.
These conditions imply allows_numeric = false.
"""


def summarize_conditions_by_feature(conditions):
    """
    For each condition in a rule, controls the same feature's value thresholds by
    preserving the highest threshold for '>', the lower threshold for '<=' and
    registers whether the accept_missing is accepted by all the conditions.
    If the same feature appears more than once with different values:
    - incorporate conditions that include the others: e.g. feat1 > 2 , feat1>5 ----> feat1>5
    - if there is at least one condition that excludes missing values, allow_missing becomes False
    - If no numeric value satisfies all conditions, set allows_numeric to False and clear the bounds in the summary.
    E.g., feat1>5 and feat1<=5.
    :param conditions: conditions of a rule in the shape rule["conditions"]
    :return: dictionary containing the summary for a single rule
    """
    constraints = {}

    for condition in conditions:
        feature_name = condition["feature_name"]

        if feature_name not in constraints:
            constraints[feature_name] = { #just an initialization
                "lower_exclusive": None, #<
                "upper_inclusive": None,#>=
                "allows_numeric": True,#IS NOT MISSING
                "allows_missing": True#IS MISSING
            }

        feature_constraints = constraints[feature_name]
        operator = condition["operator"]

        if operator == "IS MISSING":
            feature_constraints["allows_numeric"] = False

        elif operator == "IS NOT MISSING":
            feature_constraints["allows_missing"] = False

        elif operator in (">", "<="):
            threshold = condition["threshold"]

            if condition["accepts_missing"] is not True:
                feature_constraints["allows_missing"] = False

            if math.isnan(threshold):
                feature_constraints["allows_numeric"] = False

            elif operator == ">":
                current_lower = feature_constraints["lower_exclusive"]

                if current_lower is None or threshold > current_lower:
                    feature_constraints["lower_exclusive"] = threshold

            elif threshold != math.inf:
                current_upper = feature_constraints["upper_inclusive"]

                if current_upper is None or threshold < current_upper:
                    feature_constraints["upper_inclusive"] = threshold

        else:
            raise ValueError(f"Unsupported operator: {operator}")

    for feature_constraints in constraints.values():
        lower = feature_constraints["lower_exclusive"]
        upper = feature_constraints["upper_inclusive"]

        if lower == math.inf:
            feature_constraints["allows_numeric"] = False
        elif lower is not None and upper is not None and lower >= upper:
            feature_constraints["allows_numeric"] = False

        if not feature_constraints["allows_numeric"]:
            feature_constraints["lower_exclusive"] = None
            feature_constraints["upper_inclusive"] = None

    return constraints

def remove_redundant_conditions(rule):
    """
    Starting from a rule, extract the summary of the redundant conditions and tries to remove them
    if they do not respect the required thresholds, starting from the last condition.
    The simplification is performed only if it does not change the meaning.

    :param rule: a rule
    :return: simplified rule
    """
    remaining_conditions = list(rule["conditions"])
    original_constraints = summarize_conditions_by_feature(remaining_conditions)

    for index in range(len(remaining_conditions) - 1, -1, -1): #starts from last condition till the first one
        trial_conditions = []

        for condition_index, condition in enumerate(remaining_conditions):
            if condition_index != index:
                trial_conditions.append(condition)

        trial_constraints = summarize_conditions_by_feature(trial_conditions)

        if trial_constraints == original_constraints:
            remaining_conditions = trial_conditions

    simplified_rule = rule.copy()
    simplified_rule["conditions"] = remaining_conditions

    return simplified_rule

def antecedent_implies(first_summary, second_summary):
    """
    Returns True if every row that satisfies the first antecedent
    also satisfies the second antecedent.

    Both arguments come from summarize_conditions_by_feature.
    Compare numeric bounds and missing values for each feature.
    E.g.,
    first summary = x>5 and x<=8 and accept_missing = false
    second summary = x>2 and x<=10 and accept_missing = false
    since the first interval (5, 8] is completely included into (2, 10],
    the first, implies the second. So, the interval to be considered
    is x>5 and x<=8
    """
    for first_feature in first_summary.values():
        if not first_feature["allows_numeric"] and not first_feature["allows_missing"]:
            # The first antecedent never activates, so it has no counterexample
            return True

    unrestricted_feature = {
        "lower_exclusive": None,
        "upper_inclusive": None,
        "allows_numeric": True,
        "allows_missing": True
    }

    for feature_name, second_feature in second_summary.items():
        first_feature = first_summary.get(feature_name, unrestricted_feature)

        # A missing value accepted by the first must also pass the second
        if first_feature["allows_missing"] and not second_feature["allows_missing"]:
            return False

        if first_feature["allows_numeric"]:
            if not second_feature["allows_numeric"]:
                return False

            first_lower = first_feature["lower_exclusive"]
            second_lower = second_feature["lower_exclusive"]
            if second_lower is not None:
                if first_lower is None or first_lower < second_lower:
                    return False

            first_upper = first_feature["upper_inclusive"]
            second_upper = second_feature["upper_inclusive"]
            if second_upper is not None:
                if first_upper is None or first_upper > second_upper:
                    return False

    return True

def find_rule_relationships(rules, id_field):
    """
    Compares every pair of rules and returns the relationships found.
    Use id_field to read the rule identifier, for example
    "frequency_rank" for frequent rules or "rule_id" for all rules.
    For a strict inclusion, first_rule_id identifies the more
    specific rule and second_rule_id identifies the more general rule.
    """
    summaries = []

    for rule in rules:
        summary = summarize_conditions_by_feature(rule["conditions"])
        summaries.append(summary)

    relationships = []

    for first_index in range(len(rules)):
        for second_index in range(first_index + 1, len(rules)):
            first_implies_second = antecedent_implies(
                summaries[first_index], summaries[second_index]
            )
            second_implies_first = antecedent_implies(
                summaries[second_index], summaries[first_index]
            )

            first_rule = rules[first_index]
            second_rule = rules[second_index]

            if first_implies_second and second_implies_first:
                relationship_type = "equivalent_antecedents"
            elif first_implies_second:
                relationship_type = "strict_inclusion"
            elif second_implies_first:
                relationship_type = "strict_inclusion"
                first_rule, second_rule = second_rule, first_rule
            else:
                continue

            relationships.append({
                "relationship": relationship_type,
                "first_rule_id": first_rule[id_field],
                "second_rule_id": second_rule[id_field],
                "first_class": first_rule["predicted_class_label"],
                "second_class": second_rule["predicted_class_label"]
            })

    return relationships

def rule_equivalence_key(rule):
    """
    Returns a key built from the rule's antecedent and predicted class.
    Rules with the same key can be grouped as equivalent rules.
    """
    summary = summarize_conditions_by_feature(rule["conditions"])
    predicted_class = str(rule["predicted_class_label"])
    feature_constraints = []

    for feature_name in sorted(summary):
        feature = summary[feature_name]
        lower = feature["lower_exclusive"]
        upper = feature["upper_inclusive"]
        allows_numeric = feature["allows_numeric"]
        allows_missing = feature["allows_missing"]

        if not allows_numeric and not allows_missing:
            # One impossible condition makes the entire antecedent impossible.
            return ("never_activates", predicted_class)

        if allows_numeric and allows_missing and lower is None and upper is None:
            # This feature accepts every value, including missing values.
            continue

        feature_constraints.append(
            (feature_name, lower, upper, allows_numeric, allows_missing)
        )

    return (tuple(feature_constraints), predicted_class)


def deduplicate_rules(rules, preferred_class=None):
    """Deduplicate rules and optionally resolve competing consequents, i.e., if preferred_class is passed
    by the user, in case of logically equivalent rules, with respect to the antecedent,
    3REx will store the rule having the preferred conclusion."""
    # Find antecedents for which the preferred class is actually present.
    preferred_antecedents = set()
    if preferred_class is not None:
        preferred_class = str(preferred_class)
        for rule in rules:
            if str(rule["predicted_class_label"]) == preferred_class:
                antecedent, _ = rule_equivalence_key(rule)
                if antecedent != "never_activates":
                    preferred_antecedents.add(antecedent)

    # Keep the first eligible rule for each antecedent and predicted class.
    seen_keys = set()
    retained_rules = []

    for rule in rules:
        antecedent, predicted_class = rule_equivalence_key(rule)

        if antecedent in preferred_antecedents and predicted_class != preferred_class:
            continue

        key = (antecedent, predicted_class)
        if key in seen_keys:
            continue

        seen_keys.add(key)
        retained_rules.append(rule)

    return retained_rules