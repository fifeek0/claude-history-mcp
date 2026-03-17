"""Unit tests for discover_topics()."""

from claude_history.topics import discover_topics


def test_fewer_than_5_docs_returns_general():
    docs = ["hello world", "foo bar", "baz qux"]
    model = discover_topics(docs)
    assert all(label == "General" for label in model.labels)
    assert model.topic_names == ["General"]


def test_distinct_clusters_form():
    """3 groups of 10 docs with distinct vocabulary should form 3 clusters."""
    group_a = ["python machine learning tensorflow keras neural network"] * 10
    group_b = ["javascript react frontend browser html css dom"] * 10
    group_c = ["database sql postgres query index migration schema"] * 10
    docs = group_a + group_b + group_c

    model = discover_topics(docs, min_topics=3, max_topics=5)

    # All docs in group_a should share a label
    labels_a = set(model.labels[:10])
    labels_b = set(model.labels[10:20])
    labels_c = set(model.labels[20:30])

    assert len(labels_a) == 1, f"Group A has multiple labels: {labels_a}"
    assert len(labels_b) == 1, f"Group B has multiple labels: {labels_b}"
    assert len(labels_c) == 1, f"Group C has multiple labels: {labels_c}"

    # All three groups should have different labels
    assert labels_a != labels_b
    assert labels_b != labels_c
    assert labels_a != labels_c


def test_topic_names_contain_relevant_keywords():
    """Topic names should contain keywords from the cluster's vocabulary."""
    group_a = ["python machine learning tensorflow keras neural network deep"] * 10
    group_b = ["javascript react frontend browser html css webpack"] * 10
    docs = group_a + group_b

    model = discover_topics(docs, min_topics=2, max_topics=4)

    label_a = model.labels[0]
    label_b = model.labels[10]

    # The topic name for group A should contain ML-related terms
    a_keywords = {"python", "machine", "learning", "tensorflow", "keras", "neural", "network", "deep"}
    b_keywords = {"javascript", "react", "frontend", "browser", "html", "css", "webpack"}

    a_name_words = set(label_a.lower().replace("/", " ").split())
    b_name_words = set(label_b.lower().replace("/", " ").split())

    assert a_name_words & a_keywords, f"Topic A name '{label_a}' has no ML keywords"
    assert b_name_words & b_keywords, f"Topic B name '{label_b}' has no JS keywords"


def test_deterministic_results():
    """Two calls with same data should produce identical results."""
    docs = ["python machine learning"] * 10 + ["javascript react frontend"] * 10
    model1 = discover_topics(docs, min_topics=2, max_topics=4)
    model2 = discover_topics(docs, min_topics=2, max_topics=4)

    assert model1.labels == model2.labels
    assert model1.topic_names == model2.topic_names


def test_topic_keywords_populated():
    """Each topic should have a non-empty keywords list."""
    docs = ["python tensorflow keras"] * 10 + ["react javascript html"] * 10
    model = discover_topics(docs, min_topics=2, max_topics=4)

    for name in model.topic_names:
        assert name in model.topic_keywords
        assert len(model.topic_keywords[name]) > 0, f"Topic '{name}' has no keywords"


def test_empty_vocabulary_fallback():
    """When all docs are identical (max_df eliminates all features), fallback to General."""
    docs = ["identical document text here"] * 20
    model = discover_topics(docs)

    assert all(label == "General" for label in model.labels)
    assert model.topic_names == ["General"]
