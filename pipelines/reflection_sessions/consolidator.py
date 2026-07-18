"""
Post-Processing Consolidator for reflection sessions.

Borrows two strategies from the learning_threads pipeline:

1. SEMANTIC DEDUPLICATION (from Concept merging)
   Near-duplicate detection via cosine similarity on refined_insight embeddings.
   Same trigger event vented across multiple days → merge into one canonical
   record with a frequency count. Prevents the pattern heatmap from inflating
   repeated rumination as independent events.

2. VECTOR CLUSTERING → LLM MACRO-PATTERN DISCOVERY (from Thread clustering)
   Bottom-up unsupervised clustering (HDBSCAN) on embeddings to discover
   natural groupings that the pre-defined pattern_type dictionary may miss.
   Then LLM names each cluster as a macro_theme (e.g., "职场技术能力被低估
   引发的自我怀疑循环"). This becomes a higher-order lens for the heatmap.

Run standalone:
  python -m pipelines.reflection_sessions.consolidator \
    --input output/reflection_sessions/XXXX_reflection_sessions.json \
    --embeddings temp/reflection_sessions/XXXX_embeddings.npy

Or called programmatically from pipeline.py as Stage 4.
"""

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from openai import OpenAI

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Semantic Deduplication
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class DeduplicatedRecord:
    """A canonical record after merging near-duplicates."""
    canonical_index: int
    merged_indices: list[int] = field(default_factory=list)
    frequency: int = 1
    first_seen: str = ""
    last_seen: str = ""


def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Cosine similarity matrix from L2-normalized embeddings."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    normalized = embeddings / norms
    return normalized @ normalized.T


def deduplicate(
    embeddings: np.ndarray,
    timestamps: list[str],
    threshold: float = 0.88,
) -> list[DeduplicatedRecord]:
    """
    Find near-duplicate reflection entries via cosine similarity.

    For each group of duplicates (similarity > threshold), keeps the
    earliest entry as canonical and records how many times the same
    thought/event recurred.

    Returns one DeduplicatedRecord per canonical entry.
    """
    n = len(embeddings)
    sim_matrix = compute_similarity_matrix(embeddings)

    merged_into: dict[int, int] = {}
    records: dict[int, DeduplicatedRecord] = {}

    for i in range(n):
        if i in merged_into:
            continue

        rec = DeduplicatedRecord(
            canonical_index=i,
            merged_indices=[i],
            frequency=1,
            first_seen=timestamps[i],
            last_seen=timestamps[i],
        )

        for j in range(i + 1, n):
            if j in merged_into:
                continue
            if sim_matrix[i, j] > threshold:
                merged_into[j] = i
                rec.merged_indices.append(j)
                rec.frequency += 1
                if timestamps[j] < rec.first_seen:
                    rec.first_seen = timestamps[j]
                if timestamps[j] > rec.last_seen:
                    rec.last_seen = timestamps[j]

        records[i] = rec

    canonical = sorted(records.values(), key=lambda r: r.first_seen)
    duplicates_found = sum(r.frequency - 1 for r in canonical)

    logger.info(
        f"Deduplication: {n} → {len(canonical)} canonical records "
        f"({duplicates_found} near-duplicates merged, threshold={threshold})"
    )

    if duplicates_found > 0:
        top_recurring = sorted(canonical, key=lambda r: -r.frequency)[:5]
        for r in top_recurring:
            if r.frequency > 1:
                logger.info(
                    f"  Recurring x{r.frequency}: index={r.canonical_index} "
                    f"({r.first_seen[:10]} → {r.last_seen[:10]})"
                )

    return canonical


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Vector Clustering → Macro-Pattern Discovery
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class PatternCluster:
    """A discovered macro-pattern from unsupervised clustering."""
    cluster_id: int
    member_indices: list[int] = field(default_factory=list)
    macro_theme: str = ""
    sample_insights: list[str] = field(default_factory=list)
    dominant_domain: str = ""
    dominant_pattern_type: str = ""
    size: int = 0


def cluster_embeddings(
    embeddings: np.ndarray,
    min_cluster_size: int = 5,
    min_samples: int = 3,
) -> tuple[np.ndarray, int]:
    """
    HDBSCAN clustering on embeddings.
    Falls back to KMeans if HDBSCAN is not installed.

    Returns (labels_array, n_clusters).
    Labels of -1 indicate noise/unclustered points.
    """
    try:
        from hdbscan import HDBSCAN

        # L2-normalize → euclidean distance ≡ cosine distance on unit sphere
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normed = embeddings / norms

        clusterer = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
        )
        labels = clusterer.fit_predict(normed)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        noise_count = (labels == -1).sum()
        logger.info(
            f"HDBSCAN: {n_clusters} clusters found, "
            f"{noise_count} noise points"
        )
        return labels, n_clusters

    except ImportError:
        logger.warning("hdbscan not installed, falling back to KMeans (k=15)")
        from sklearn.cluster import KMeans
        k = min(15, len(embeddings) // 5)
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        logger.info(f"KMeans: {k} clusters")
        return labels, k


def name_clusters_with_llm(
    clusters: list[PatternCluster],
    api_key: Optional[str] = None,
    model_id: str = "gpt-4o-mini",
) -> list[PatternCluster]:
    """
    Send each cluster's sample insights to LLM for macro-theme naming.
    Cheap model is sufficient — this is a summarization task, not extraction.
    """
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    prompt_template = """以下是同一个聚类中的多条自我反思记录摘要。请用一句精炼的中文总结这个聚类的宏观主题/行为模式。

要求：
- 不超过 30 个字
- 要有心理洞察深度，不要只是表面描述
- 格式示例："职场技术能力被低估引发的过度准备循环"

聚类样本（{n} 条中的代表）：
{samples}

直接输出主题名称，不要加任何额外解释。"""

    for cluster in clusters:
        if not cluster.sample_insights:
            continue

        samples_text = "\n".join(
            f"- {s[:200]}" for s in cluster.sample_insights[:8]
        )

        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[{
                    "role": "user",
                    "content": prompt_template.format(
                        n=cluster.size,
                        samples=samples_text,
                    ),
                }],
                temperature=0.3,
                max_tokens=100,
            )
            cluster.macro_theme = response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Failed to name cluster {cluster.cluster_id}: {e}")
            cluster.macro_theme = f"Cluster_{cluster.cluster_id}"

    return clusters


def discover_patterns(
    embeddings: np.ndarray,
    refined_insights: list[str],
    domains: list[str],
    pattern_types: list[str],
    min_cluster_size: int = 5,
    min_samples: int = 3,
    api_key: Optional[str] = None,
) -> list[PatternCluster]:
    """
    Full pipeline: cluster embeddings → build cluster profiles → LLM naming.
    """
    labels, n_clusters = cluster_embeddings(
        embeddings, min_cluster_size=min_cluster_size, min_samples=min_samples
    )

    cluster_map: dict[int, PatternCluster] = {}
    for idx, label in enumerate(labels):
        if label == -1:
            continue
        if label not in cluster_map:
            cluster_map[label] = PatternCluster(
                cluster_id=int(label),
                member_indices=[],
                sample_insights=[],
            )
        pc = cluster_map[label]
        pc.member_indices.append(idx)
        pc.sample_insights.append(refined_insights[idx])
        pc.size += 1

    for pc in cluster_map.values():
        cluster_domains = [domains[i] for i in pc.member_indices]
        cluster_patterns = [pattern_types[i] for i in pc.member_indices]

        from collections import Counter
        if cluster_domains:
            pc.dominant_domain = Counter(cluster_domains).most_common(1)[0][0]
        if cluster_patterns:
            pc.dominant_pattern_type = Counter(cluster_patterns).most_common(1)[0][0]

    clusters = sorted(cluster_map.values(), key=lambda c: -c.size)

    logger.info(f"Built {len(clusters)} cluster profiles:")
    for c in clusters[:10]:
        logger.info(
            f"  Cluster {c.cluster_id}: {c.size} items, "
            f"domain={c.dominant_domain}, pattern={c.dominant_pattern_type}"
        )

    clusters = name_clusters_with_llm(clusters, api_key=api_key)

    for c in clusters[:10]:
        logger.info(f"  Cluster {c.cluster_id}: \"{c.macro_theme}\" ({c.size} items)")

    return clusters


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Convenience: run both steps and produce a consolidated report
# ═══════════════════════════════════════════════════════════════════════════════

def consolidate(
    results_with_embeddings: list[tuple],
    dedup_threshold: float = 0.88,
    min_cluster_size: int = 5,
    min_samples: int = 3,
    api_key: Optional[str] = None,
) -> dict:
    """
    Run deduplication + clustering on vectorized results.

    Args:
        results_with_embeddings: list of (RefinedResult, embedding_vector) tuples
        dedup_threshold: cosine similarity threshold for near-duplicate merging
        min_cluster_size: minimum HDBSCAN cluster size
        api_key: OpenAI API key for cluster naming

    Returns:
        dict with 'dedup_records', 'clusters', 'stats'
    """
    results = [r for r, _ in results_with_embeddings]
    embeddings = np.array([e for _, e in results_with_embeddings])
    timestamps = [r.timestamp for r in results]
    insights = [r.refined_insight for r in results]
    domains = [r.domain for r in results]
    patterns = [r.pattern_type for r in results]

    dedup_records = deduplicate(embeddings, timestamps, threshold=dedup_threshold)

    canonical_indices = [r.canonical_index for r in dedup_records]
    canonical_embeddings = embeddings[canonical_indices]
    canonical_insights = [insights[i] for i in canonical_indices]
    canonical_domains = [domains[i] for i in canonical_indices]
    canonical_patterns = [patterns[i] for i in canonical_indices]

    clusters = []
    if len(canonical_embeddings) >= min_cluster_size * 2:
        clusters = discover_patterns(
            canonical_embeddings,
            canonical_insights,
            canonical_domains,
            canonical_patterns,
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            api_key=api_key,
        )

    recurring = [r for r in dedup_records if r.frequency > 1]
    stats = {
        "total_input": len(results),
        "canonical_after_dedup": len(dedup_records),
        "duplicates_merged": len(results) - len(dedup_records),
        "recurring_patterns": len(recurring),
        "top_recurring_frequency": max((r.frequency for r in recurring), default=0),
        "clusters_discovered": len(clusters),
        "noise_unclustered": len(canonical_embeddings) - sum(c.size for c in clusters),
    }

    logger.info(f"Consolidation stats: {json.dumps(stats, ensure_ascii=False)}")
    return {
        "dedup_records": dedup_records,
        "clusters": clusters,
        "stats": stats,
    }


def save_consolidation_report(
    consolidation: dict,
    results: list,
    output_path: Path,
):
    """Save human-readable consolidation report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "stats": consolidation["stats"],
        "clusters": [],
        "recurring_events": [],
    }

    for cluster in consolidation["clusters"]:
        report["clusters"].append({
            "cluster_id": cluster.cluster_id,
            "macro_theme": cluster.macro_theme,
            "size": cluster.size,
            "dominant_domain": cluster.dominant_domain,
            "dominant_pattern_type": cluster.dominant_pattern_type,
            "sample_insights": cluster.sample_insights[:3],
        })

    for rec in consolidation["dedup_records"]:
        if rec.frequency > 1:
            report["recurring_events"].append({
                "canonical_index": rec.canonical_index,
                "frequency": rec.frequency,
                "first_seen": rec.first_seen,
                "last_seen": rec.last_seen,
                "insight": results[rec.canonical_index].refined_insight
                           if rec.canonical_index < len(results) else "",
            })

    report["recurring_events"].sort(key=lambda x: -x["frequency"])

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    logger.info(f"Consolidation report saved to {output_path}")
