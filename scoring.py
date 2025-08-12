def compute_score(answers, question_weights: dict, document_weights: dict):
    # Simple scoring: if answer contains "Yes" or "No" we consider it correct as a heuristic.
    # This is just a helper to reproduce the contest scoring example.
    total = 0.0
    for i, ans in enumerate(answers):
        qw = float(question_weights.get(str(i), 1.0))
        # choose highest scoring doc among supporting clauses
        doc_weight = 1.0
        if ans["supporting_clauses"]:
            top_doc = ans["supporting_clauses"][0]["doc_id"]
            doc_weight = float(document_weights.get(str(top_doc), 1.0))
        correct = 0
        # heuristic check
        if "yes" in ans["answer"].lower() or "no" in ans["answer"].lower():
            correct = 1
        total += correct * qw * doc_weight
    return total
