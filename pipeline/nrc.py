"""用于三阶段症状pipeline的NRC（Null Rejection Competition）。

解码器保持NER跨度固定。对每个检出的跨度，其候选层恰好包含
两个节点：最佳候选——得分最高的规范化候选与其argmax状态的组合——
以及一个null节点。
该层仅用局部证据（NER置信度、规范化置信度和状态分类器后验）
选取，因此null节点能在弱跨度进入对话级聚合之前将其拒绝。

本模块有意不含任何模型代码。它消费NER、规范化和局部状态分类
的缓存输出。允许缓存中每个mention含多个候选；解码器只保留
最强的那一个。
"""

import math
from collections import defaultdict


EPS = 1e-8
STATUS_LABELS = (0, 1, 2)


def _safe_log(value):
    return math.log(max(float(value), EPS))


def _speaker_text(value):
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else ""
    return str(value or "")


def compute_local_score(node, weights=None):
    """为一个规范化--状态节点或null节点打分。"""
    weights = weights or {"ner": 1.0, "norm": 1.0, "cls": 1.0}
    if node.get("is_null"):
        return float(weights.get("ner", 1.0)) * _safe_log(node.get("null_score", 0.05))
    probabilities = node.get("status_probs") or [1.0 / 3.0] * 3
    status = int(node["status"])
    return (
        float(weights.get("ner", 1.0)) * _safe_log(node.get("ner_score", 0.5))
        + float(weights.get("norm", 1.0)) * _safe_log(node.get("norm_score", 1.0 / 3.0))
        + float(weights.get("cls", 1.0)) * _safe_log(probabilities[status])
    )


def _best_candidate(mention):
    """选出最强的缓存候选：规范化得分最高，状态取其argmax。"""
    candidates = mention.get("candidates", [])
    if not candidates:
        return None
    best = max(candidates, key=lambda candidate: float(candidate.get("norm_score", 0.0)))
    probabilities = [float(value) for value in best.get("status_probs", [])]
    if len(probabilities) != 3:
        return None
    status = max(range(len(probabilities)), key=lambda index: probabilities[index])
    return best, status, probabilities


def _mention_nodes(turn, mention):
    """为固定的NER跨度构建双节点候选层。"""
    nodes = []
    best = _best_candidate(mention)
    if best is not None:
        candidate, status, probabilities = best
        nodes.append({
            "is_null": False,
            "turn_index": int(turn.get("turn_index", 0)),
            "sentence_id": turn.get("sentence_id", -1),
            "speaker": _speaker_text(turn.get("speaker", "")),
            "sentence": turn.get("sentence", ""),
            "entity": mention.get("entity", ""),
            "start_position": mention.get("start_position"),
            "end_position": mention.get("end_position"),
            "ner_score": float(mention.get("ner_score", 0.5)),
            "norm": str(candidate.get("norm", "")),
            "norm_score": float(candidate.get("norm_score", 1.0 / 3.0)),
            "status": int(status),
            "status_probs": probabilities,
        })
    ner_score = float(mention.get("ner_score", 0.5))
    nodes.append({
        "is_null": True,
        "turn_index": int(turn.get("turn_index", 0)),
        "sentence_id": turn.get("sentence_id", -1),
        "speaker": _speaker_text(turn.get("speaker", "")),
        "sentence": turn.get("sentence", ""),
        "entity": mention.get("entity", ""),
        "start_position": mention.get("start_position"),
        "end_position": mention.get("end_position"),
        "null_score": max(1.0 - ner_score, EPS),
    })
    return nodes


def _expandable_mentions(turns):
    for turn_index, turn in enumerate(turns):
        turn = dict(turn)
        turn["turn_index"] = int(turn.get("turn_index", turn_index))
        for mention in turn.get("mentions", []):
            yield turn, mention


def decode_dialogue(turns, decoder_name="nrc"):
    """仅凭局部证据，在固定的NER跨度上解码一段对话。

    每个候选层独立选取：null节点通过``compute_local_score``与
    最佳规范化x状态节点竞争。由于各层不共享证据，宽度为1的
    beam即为精确解，无需跨层搜索。
    """
    selected_by_turn = defaultdict(list)
    path_score = 0.0
    for turn, mention in _expandable_mentions(turns):
        options = _mention_nodes(turn, mention)
        if not options:
            continue
        best = max(options, key=lambda node: compute_local_score(node))
        best_score = compute_local_score(best)
        path_score += best_score
        if not best.get("is_null"):
            selected_by_turn[int(best["turn_index"])].append(best)

    output = []
    for turn_index, turn in enumerate(turns):
        selected = selected_by_turn.get(int(turn.get("turn_index", turn_index)), [])
        selected.sort(key=lambda item: (
            item.get("start_position", 0), item.get("end_position", 0)
        ))
        output.append({
            "id": turn.get("id"),
            "sentence_id": turn.get("sentence_id", -1),
            "sentence": turn.get("sentence", ""),
            "ner": [{
                "start_position": node.get("start_position"),
                "end_position": node.get("end_position"),
                "entity": node.get("entity"),
                "ner_score": node.get("ner_score"),
            } for node in selected],
            "norm": [node["norm"] for node in selected],
            "clf": [int(node["status"]) for node in selected],
            "prob": [float(node["status_probs"][int(node["status"])]) for node in selected],
            "probs": [list(node["status_probs"]) for node in selected],
            "decoder": decoder_name,
            "nrc_path_score": float(path_score),
        })
    return output, float(path_score)
