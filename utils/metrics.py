from collections import defaultdict

from sklearn.metrics import confusion_matrix


STATUS_LABELS = [0, 1, 2]


def nrc_diagnostics(result_lst):
    """汇总NRC解码器保留的信息。

    有意不依赖gold标签，因此内部验证和官方开发集的预测
    都可以写入该摘要。
    """
    path_scores = [item.get("nrc_path_score") for item in result_lst
                   if item.get("nrc_path_score") is not None]
    return {
        "n_turns": len(result_lst),
        "n_decoded_turns": len(path_scores),
        "mean_path_score": sum(path_scores) / len(path_scores) if path_scores else None,
        "min_path_score": min(path_scores) if path_scores else None,
        "max_path_score": max(path_scores) if path_scores else None,
        "decoder": "nrc" if path_scores else "greedy",
    }


def _set_scores(prediction, label):
    prediction, label = set(prediction), set(label)
    correct = len(prediction & label)
    precision = correct / len(prediction) if prediction else (1.0 if not label else 0.0)
    recall = correct / len(label) if label else (1.0 if not prediction else 0.0)
    f1 = 2 * correct / (len(prediction) + len(label)) if prediction or label else 1.0
    return precision, recall, f1


def compute_prf(preds, labels, skip_empty_gold=True):
    """计算实例级集合P/R/F1的算术平均值，作为LSSI和GSSI的正式口径。"""
    scores = []
    for pred, label in zip(preds, labels):
        if skip_empty_gold and not label:
            continue
        scores.append(_set_scores(pred, label))
    if not scores:
        return 0.0, 0.0, 0.0
    precision = sum(score[0] for score in scores) / len(scores)
    recall = sum(score[1] for score in scores) / len(scores)
    f1 = sum(score[2] for score in scores) / len(scores)
    return precision, recall, f1


def evaluate_local(result_lst, label_data, symptom_norm_dict):
    labels_lst = []
    for data in label_data:
        label_lst = []
        for sym_norm, sym_type in zip(data["symptom_norm"], data["symptom_type"]):
            label_lst.append(symptom_norm_dict[sym_norm] * 3 + int(sym_type))
        labels_lst.append(label_lst)

    preds_lst = []
    for result in result_lst:
        pred_lst = []
        for sym_norm, sym_type in zip(result["norm"], result["clf"]):
            pred_lst.append(symptom_norm_dict[sym_norm] * 3 + int(sym_type))
        preds_lst.append(pred_lst)

    return compute_prf(preds_lst, labels_lst)


def local_prediction_records(local_predictions, label_data):
    """把嵌套的句级预测对齐到每条gold语句。

    ``evaluate_local``使用按位置的记录；基线解码器天然产出
    ``{dialogue_id: {sentence_id: {symptom: status}}}``。按标注顺序
    构造记录，能让缺失的预测显式成为空集合，而不是把那些语句从
    LSSI分母中悄悄剔除。
    """
    records = []
    for dialogue_id, dialogue in label_data.items():
        for turn in dialogue["dialogue"]:
            predictions = local_predictions.get(str(dialogue_id), {}).get(
                str(turn["sentence_id"]), {}
            )
            records.append({
                "id": str(dialogue_id),
                "sentence_id": str(turn["sentence_id"]),
                "norm": list(predictions),
                "clf": [int(status) for status in predictions.values()],
            })
    return records


def evaluate_global(result_dict, label_dict, symptom_norm_dict, skip_empty_gold=True):
    label_symid_dict, label_sym_dict = {}, {}
    for dial_id, content in label_dict.items():
        label = content["implicit_info"]["Symptom"]
        label_sym_dict[dial_id] = list(label.keys())
        label_symid_dict[dial_id] = [symptom_norm_dict[sym] * 3 + int(res) for sym, res in label.items()]

    pred_symid_dict, pred_sym_dict = {}, {}
    for dial_id, pred in result_dict.items():
        pred_sym_dict[dial_id] = list(pred.keys())
        pred_symid_dict[dial_id] = [symptom_norm_dict[sym] * 3 + int(res) for sym, res in pred.items()]

    label_symid_lst = [label_symid_dict.get(did, []) for did in label_symid_dict]
    pred_symid_lst = [pred_symid_dict.get(did, []) for did in label_symid_dict]
    p_sym_status, r_sym_status, f1_sym_status = compute_prf(
        pred_symid_lst, label_symid_lst, skip_empty_gold=skip_empty_gold
    )

    label_sym_lst = [label_sym_dict.get(did, []) for did in label_sym_dict]
    pred_sym_lst = [pred_sym_dict.get(did, []) for did in label_sym_dict]
    p_sym, r_sym, f1_sym = compute_prf(pred_sym_lst, label_sym_lst, skip_empty_gold=skip_empty_gold)

    label_lst, pred_lst = [], []
    missing = 0
    spurious = 0
    label_dict_full = {}
    for did, content in label_dict.items():
        label_dict_full[did] = content["implicit_info"]["Symptom"]
    for did, label in label_dict_full.items():
        pred = result_dict.get(did, {})
        for sym in label:
            if sym in pred:
                label_lst.append(int(label[sym]))
                pred_lst.append(int(pred[sym]))
            else:
                missing += 1
        spurious += sum(sym not in label for sym in pred)
    cm = confusion_matrix(label_lst, pred_lst, labels=STATUS_LABELS).tolist() if label_lst else None

    return {
        "symptom_status": {"precision": p_sym_status, "recall": r_sym_status, "f1": f1_sym_status},
        "symptom_only": {"precision": p_sym, "recall": r_sym, "f1": f1_sym},
        "confusion_matrix": cm,
        "status_confusion_labels": STATUS_LABELS,
        "unmatched_gold_symptoms": missing,
        "spurious_predicted_symptoms": spurious,
        "skip_empty_gold": skip_empty_gold,
        "n_dialogues": len(label_dict),
        "nonempty_gold_dialogues": sum(bool(label) for label in label_sym_dict.values()),
        "excluded_empty_gold_dialogues": (
            sum(not label for label in label_sym_dict.values()) if skip_empty_gold else 0
        ),
    }


def aggregate_predictions(result_lst, threshold=0.5, strategy="max_confidence"):
    """按照可复现的命名规则将mention级预测聚合为对话级预测。"""
    valid_strategies = {"max_confidence", "latest_mention", "majority_vote", "mean_probability"}
    if strategy not in valid_strategies:
        raise ValueError(f"未知的聚合策略：{strategy}")

    grouped = defaultdict(lambda: defaultdict(list))
    for result in result_lst:
        for index, (norm, label, confidence) in enumerate(zip(result.get("norm", []), result.get("clf", []), result.get("prob", []))):
            probabilities = result["probs"][index]
            grouped[result["id"]][norm].append({
                "label": int(label),
                "confidence": float(confidence),
                "probs": [float(value) for value in probabilities],
                "sentence_id": int(result.get("sentence_id", -1)),
            })

    output = {}
    for dialogue_id, symptoms in grouped.items():
        output[dialogue_id] = {}
        for symptom, mentions in symptoms.items():
            if strategy == "max_confidence":
                selected = max(mentions, key=lambda item: (item["confidence"], item["sentence_id"]))
                label, confidence = selected["label"], selected["confidence"]
            elif strategy == "latest_mention":
                selected = max(mentions, key=lambda item: item["sentence_id"])
                label, confidence = selected["label"], selected["confidence"]
            else:
                mean_probs = [sum(item["probs"][cls] for item in mentions) / len(mentions) for cls in range(3)]
                if strategy == "majority_vote":
                    votes = [sum(item["label"] == cls for item in mentions) for cls in range(3)]
                    label = max(range(3), key=lambda cls: (votes[cls], mean_probs[cls], -cls))
                else:
                    label = max(range(3), key=lambda cls: (mean_probs[cls], -cls))
                confidence = mean_probs[label]
            if confidence > threshold:
                output[dialogue_id][symptom] = str(label)
    return output


def aggregate_hard_mentions(mentions, strategy="latest_mention"):
    if strategy not in {"latest_mention", "majority_vote"}:
        raise ValueError("Hard-label aggregation supports latest_mention and majority_vote only")
    grouped = defaultdict(list)
    for mention in mentions:
        grouped[mention["symptom"]].append(mention)
    output = {}
    for symptom, candidates in grouped.items():
        eligible = candidates
        if strategy == "majority_vote":
            votes = {status: sum(item["status"] == status for item in candidates)
                     for status in ("0", "1", "2")}
            highest = max(votes.values())
            eligible = [item for item in candidates if votes[item["status"]] == highest]
        selected = max(eligible, key=lambda item: (
            item["turn_index"], item["start"], item["end"], item["mention_id"],
        ))
        output[symptom] = selected["status"]
    return output

