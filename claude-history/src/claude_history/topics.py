"""Dynamic topic discovery via TF-IDF + KMeans clustering."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class TopicModel:
    labels: list[str]  # topic label per document (same index as input)
    topic_names: list[str]  # unique topic names
    topic_keywords: dict[str, list[str]]  # topic_name -> top keywords


def discover_topics(
    documents: list[str],
    max_topics: int = 15,
    min_topics: int = 3,
) -> TopicModel:
    """Cluster documents into topics using TF-IDF + KMeans.

    1. Vectorize with TF-IDF (max 2000 features, English stop words removed).
    2. Pick k = clamp(len(documents) // 15, min_topics, max_topics).
    3. Run KMeans(n_clusters=k).
    4. Name each cluster by its top-3 TF-IDF terms joined with " / ".
    5. For fewer than 5 documents, skip clustering — return "General" for all.
    """
    if len(documents) < 5:
        return TopicModel(
            labels=["General"] * len(documents),
            topic_names=["General"],
            topic_keywords={"General": []},
        )

    vectorizer = TfidfVectorizer(
        max_features=2000,
        stop_words="english",
        min_df=2,
        max_df=0.8,
    )
    try:
        tfidf_matrix = vectorizer.fit_transform(documents)
    except ValueError:
        # All terms pruned (e.g. identical documents where max_df removes everything)
        return TopicModel(
            labels=["General"] * len(documents),
            topic_names=["General"],
            topic_keywords={"General": []},
        )

    # If vectorizer produced no features, fall back
    if tfidf_matrix.shape[1] == 0:
        return TopicModel(
            labels=["General"] * len(documents),
            topic_names=["General"],
            topic_keywords={"General": []},
        )

    k = max(min_topics, min(max_topics, len(documents) // 15))
    # Don't create more clusters than documents or features
    k = min(k, len(documents), tfidf_matrix.shape[1])

    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(tfidf_matrix)

    feature_names = vectorizer.get_feature_names_out()

    # Build topic names from top-3 terms per cluster center
    topic_keywords: dict[str, list[str]] = {}
    cluster_to_name: dict[int, str] = {}

    for cluster_id in range(k):
        center = km.cluster_centers_[cluster_id]
        top_indices = center.argsort()[::-1][:3]
        top_terms = [feature_names[i] for i in top_indices]
        name = " / ".join(top_terms)
        cluster_to_name[cluster_id] = name
        topic_keywords[name] = list(feature_names[i] for i in center.argsort()[::-1][:10])

    labels = [cluster_to_name[c] for c in km.labels_]
    topic_names = list(cluster_to_name.values())

    return TopicModel(
        labels=labels,
        topic_names=topic_names,
        topic_keywords=topic_keywords,
    )
