"""监督基线共用的定宽对话上下文构建。"""

import os

# 中文BERT编码器会在文本前后加[CLS]和[SEP]。把文本本身限制在
# 254个Unicode字符以内，既保持在256位的共享模型预算之内，又使
# 字符级CNN/LSTM的输入精确。更宽的窗口（如cwl-9/cwl-11）通过
# CONTEXT_MAX_CHARS连同CLASSIFIER_MAX_LENGTH提高该预算；二者在
# import时读取一次。
SUPERVISED_CONTEXT_MAX_CHARS = int(os.environ.get("CONTEXT_MAX_CHARS", "254"))
CONTEXT_SEPARATOR = "[SEP]"
STATUS_WINDOW_RADIUS = 3


def speaker_tag(turn):
    return str(turn["speaker"])[0]


def formatted_turn(turn):
    return f"{speaker_tag(turn)}:{turn['sentence']}"


def _compact_context_parts(parts, target_index, max_chars=SUPERVISED_CONTEXT_MAX_CHARS):
    """返回压缩后的上下文槽位，同时完整保留目标槽位。"""
    if not 0 <= target_index < len(parts):
        raise IndexError("target_index is outside the context parts")
    separator_chars = len(CONTEXT_SEPARATOR) * (len(parts) - 1)
    target = parts[target_index]
    if len(target) + separator_chars > max_chars:
        raise ValueError("The target turn exceeds the shared context character budget")

    compacted = [""] * len(parts)
    compacted[target_index] = target
    remaining = max_chars - separator_chars - len(target)

    # 两侧并行分配剩余容量，从紧邻的一侧向外扩展。一侧未用完的容量
    # 事后再补给另一侧。
    left_budget = remaining // 2
    right_budget = remaining - left_budget
    used = 0
    for indices, budget in (
        (range(target_index - 1, -1, -1), left_budget),
        (range(target_index + 1, len(parts)), right_budget),
    ):
        for part_index in indices:
            if budget <= 0:
                break
            kept = parts[part_index][:budget]
            compacted[part_index] = kept
            budget -= len(kept)
            used += len(kept)

    remaining -= used
    for part_index in list(range(target_index - 1, -1, -1)) + list(range(target_index + 1, len(parts))):
        if remaining <= 0:
            break
        already_kept = len(compacted[part_index])
        addition = parts[part_index][already_kept:already_kept + remaining]
        compacted[part_index] += addition
        remaining -= len(addition)
    return compacted


def compact_context_parts(parts, target_index, max_chars=SUPERVISED_CONTEXT_MAX_CHARS):
    """在共享字符预算内保持固定槽位的上下文。"""
    compacted = _compact_context_parts(parts, target_index, max_chars)
    return CONTEXT_SEPARATOR.join(compacted)


def compact_context_parts_with_span(parts, target_index, max_chars=SUPERVISED_CONTEXT_MAX_CHARS):
    """返回压缩后的文本及目标turn的半开区间字符跨度。"""
    compacted = _compact_context_parts(parts, target_index, max_chars)
    text = CONTEXT_SEPARATOR.join(compacted)
    target_start = sum(len(part) + len(CONTEXT_SEPARATOR) for part in compacted[:target_index])
    target_end = target_start + len(compacted[target_index])
    return text, target_start, target_end


def _context_parts(turns, index, radius):
    parts = []
    dialogue_id = str(turns[index]["id"]) if "id" in turns[index] else None
    for offset in range(-radius, radius + 1):
        neighbour_index = index + offset
        if (
            0 <= neighbour_index < len(turns)
            and (dialogue_id is None or str(turns[neighbour_index].get("id")) == dialogue_id)
        ):
            parts.append(formatted_turn(turns[neighbour_index]))
        elif offset < 0:
            parts.append(f"L{abs(offset)}")
        else:
            parts.append(f"N{offset}")
    return parts


def build_context_window(turns, index, radius=3, max_chars=SUPERVISED_CONTEXT_MAX_CHARS):
    """在共享字符预算内返回居中的固定槽位上下文。"""
    return compact_context_parts(_context_parts(turns, index, radius), radius, max_chars)


def build_context_window_with_span(turns, index, radius=3, max_chars=SUPERVISED_CONTEXT_MAX_CHARS):
    """返回上下文窗口以及目标turn的字符区间。"""
    return compact_context_parts_with_span(_context_parts(turns, index, radius), radius, max_chars)


def with_context_windows(records, radius=3):
    """复制句子级记录并附上共用的模型输入字符串。"""
    result = []
    for index, record in enumerate(records):
        contextual = dict(record)
        contextual["input_text"], contextual["target_start"], contextual["target_end"] = (
            build_context_window_with_span(records, index, radius)
        )
        result.append(contextual)
    return result


def status_window(turns, index, radius=STATUS_WINDOW_RADIUS):
    """返回用于状态判定的居中turn窗口和目标位置。

    监督分类器使用上面的固定槽位窗口；分阶段LLM则接收同样的turn，
    不做254字符压缩，使句子文本保持逐字原样，可供模型直接引用。
    """
    if not 0 <= index < len(turns):
        raise IndexError("index is outside the dialogue turns")
    start, end = max(0, index - radius), min(len(turns), index + radius + 1)
    lines = [
        {"speaker": turns[j]["speaker"], "sentence": turns[j]["sentence"]}
        for j in range(start, end)
    ]
    return lines, index - start

