import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

from json_repair import repair_json
import requests

from configs.datasets import get_dataset, mappings_path
from llm.models import SymptomStatus, build_response_schema
from llm.prompts import get_prompt


STRATEGY_MAX_TOKENS = {
    "zero_shot": 1024,
    "few_shot": 1024,
    "cot": 2048,
    "cot_few_shot": 2048,
}

COT_STRATEGIES = frozenset({"cot", "cot_few_shot"})


class NonRetryableFormatError(Exception):
    """重试之后仍不满足输出契约的响应。"""


class RetryableLLMError(Exception):
    """暂时性的API或输出失败，换一次尝试可能成功。"""

    def __init__(self, message, retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


class NonRetryableLLMError(Exception):
    """API/配置的永久性失败，不应重试。"""


def _retry_delay_seconds(error, attempt, retry_delay):
    """令牌每分钟限额的重试冷却应长于一般暂时性错误。"""
    delay = retry_delay
    message = str(error).lower()
    rate_limited = "http 429" in message or "rate limit" in message or "tpm limit" in message
    if rate_limited:
        rate_limit_delay = float(os.environ.get("LLM_RATE_LIMIT_DELAY", "60"))
        max_retry_delay = float(os.environ.get("LLM_MAX_RETRY_DELAY", "300"))
        if rate_limit_delay < 0 or max_retry_delay < 0:
            raise ValueError("LLM rate-limit retry delays must be non-negative")
        delay = max(delay, min(rate_limit_delay * (2 ** attempt), max_retry_delay))
    retry_after = getattr(error, "retry_after", None)
    if retry_after is not None:
        delay = max(delay, retry_after)
    return delay


def _retry_after_seconds(response):
    """服务返回标准Retry-After响应头时读取其秒数。"""
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        return None


def load_standard_symptoms(mapping_path: str = None) -> List[str]:
    if mapping_path is None:
        mapping_path = str(mappings_path(get_dataset()))
    with open(mapping_path, "r", encoding="utf-8") as handle:
        mappings = json.load(handle)
    return list(mappings[0].keys())


def format_dialogue(data: Dict) -> str:
    return "\n".join(
        f"{turn['speaker']}：{turn['sentence']}" for turn in data["dialogue"]
    ).strip()


def _find_json_candidates(content: str) -> List[Tuple[int, str]]:
    """在分析正文与最终答案中查找括号配对的JSON对象候选。"""
    candidates = []
    start = None
    depth = 0
    in_string = False
    escaped = False

    for index, char in enumerate(content):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{" and depth == 0:
            start = index
            depth = 1
        elif char == "{" and depth > 0:
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append((start, content[start:index + 1]))
                start = None

    return candidates


def _candidate_regions(content: str, candidates: List[Tuple[int, str]]):
    """存在显式最终答案标记时，优先取标记之后的对象。"""
    markers = ("最终 JSON：", "最终JSON：", "最终答案：", "Final answer:", "Final JSON:")
    marker_positions = [content.rfind(marker) for marker in markers]
    marker_start = max(marker_positions)
    if marker_start >= 0:
        final_candidates = [item for item in candidates if item[0] >= marker_start]
        if final_candidates:
            return final_candidates
    return candidates


_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _extract_think_payload(content: str) -> Tuple[str, str]:
    """提取COT块以及其后必须紧跟的JSON文本。"""
    matches = list(_THINK_BLOCK_RE.finditer(content))
    if (
        len(matches) != 1
        or content.count("<think>") != 1
        or content.count("</think>") != 1
    ):
        raise ValueError("COT 响应必须包含且只能包含一对 <think>...</think> 标签")

    match = matches[0]
    if content[:match.start()].strip():
        raise ValueError("<think> 标签前不得包含其他文本")

    reasoning = match.group(1).strip()
    if not reasoning:
        raise ValueError("<think>...</think> 标签内的分析内容不能为空")

    json_content = content[match.end():].strip()
    if not json_content.startswith("{"):
        raise ValueError("</think> 后必须直接输出 JSON 对象")
    return reasoning, json_content


def _parse_json_candidate(json_text: str):
    try:
        return json.loads(json_text), False
    except json.JSONDecodeError:
        repaired_text = repair_json(json_text)
        if not repaired_text.strip():
            raise ValueError("repair_json 返回空字符串")
        return json.loads(repaired_text), True


def parse_llm_json(
    content: str,
    return_repaired: bool = False,
    return_metadata: bool = False,
    require_think_tags: bool = False,
):
    """解析JSON，仅在严格的``json.loads``失败后才做修复。

    ``repair_json``有意只作为字符串修复步骤使用，而不是
    替代schema校验。修复得到的对象仍会按下面的闭词表
    输出契约逐项检查。
    """
    if not isinstance(content, str) or not content.strip():
        raise ValueError("模型响应内容为空或不是字符串")

    clean_content = content.strip()
    tagged_reasoning = None
    json_content = clean_content
    if require_think_tags:
        tagged_reasoning, json_content = _extract_think_payload(clean_content)

    raw_candidates = _find_json_candidates(json_content)
    if not raw_candidates:
        # 格式有误但未截断的响应（如缺少收尾大括号），保留不完整的
        # 尾部作为修复候选。
        fallback_start = json_content.find("{")
        if fallback_start >= 0:
            raw_candidates = [(fallback_start, json_content[fallback_start:])]
    candidates = _candidate_regions(json_content, raw_candidates)
    if not candidates:
        raise ValueError("响应中未找到完整 JSON 对象")

    errors = []
    selected = None
    for start, json_text in reversed(candidates):
        try:
            parsed, repaired = _parse_json_candidate(json_text)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(str(exc))
            continue
        if isinstance(parsed, dict) and ("items" in parsed or "symptoms" in parsed):
            selected = (start, parsed, repaired)
            break
        errors.append("候选 JSON 不是预期的症状结果对象")

    if selected is None:
        detail = errors[-1] if errors else "没有可解析的候选对象"
        raise ValueError(f"repair_json 未能生成合法症状 JSON：{detail}")

    start, parsed, repaired = selected
    if require_think_tags:
        selected_text = next(
            text for candidate_start, text in candidates if candidate_start == start
        )
        if start != 0 or json_content[start + len(selected_text):].strip():
            raise ValueError("</think> 后只能有一个最终 JSON 对象")
    if tagged_reasoning is not None:
        reasoning = tagged_reasoning
    else:
        reasoning = json_content[:start].strip()
        for marker in ("最终 JSON：", "最终JSON：", "最终答案：", "Final answer:", "Final JSON:"):
            marker_index = reasoning.rfind(marker)
            if marker_index >= 0:
                reasoning = reasoning[:marker_index].strip()
                break
        for marker in ("分析过程：", "分析过程:", "analysis:", "reasoning:"):
            if reasoning.startswith(marker):
                reasoning = reasoning[len(marker):].strip()
                break

    if return_metadata:
        return parsed, repaired, reasoning
    if return_repaired:
        return parsed, repaired
    return parsed


def _normalise_output(
    parsed: Dict,
    standard_symptoms: List[str],
    require_evidence: bool,
) -> Tuple[Dict, Dict]:
    """校验数组契约，并保留可审计的过滤细节。"""
    allowed = set(standard_symptoms)
    audit = {
        "format": "items" if "items" in parsed else "unknown",
        "unknown_symptoms": [],
        "duplicate_symptoms": [],
        "trimmed_symptoms": [],
    }
    if set(parsed) != {"items"}:
        raise ValueError("根对象只能包含 items 字段")
    items = parsed["items"]
    if not isinstance(items, list):
        raise ValueError("items 必须是数组")
    result: Dict[str, str] = {}
    evidence: Dict[str, str] = {}
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"items[{index}] 必须是对象")
        expected_keys = {"symptom", "status", "evidence"} if require_evidence else {"symptom", "status"}
        if set(item) != expected_keys:
            raise ValueError(f"items[{index}] 字段必须为 {sorted(expected_keys)}")
        symptom = item["symptom"]
        status = item["status"]
        if not isinstance(symptom, str) or not symptom.strip():
            raise ValueError(f"items[{index}].symptom 必须是非空字符串")
        if not isinstance(status, str) or status not in {"0", "1", "2"}:
            raise ValueError(f"items[{index}].status 必须是 \"0\"、\"1\" 或 \"2\"")
        if symptom not in allowed:
            audit["unknown_symptoms"].append(symptom)
            continue
        if symptom in result:
            audit["duplicate_symptoms"].append(symptom)
        result[symptom] = status
        if require_evidence:
            evidence_text = item["evidence"]
            if not isinstance(evidence_text, str) or not evidence_text.strip():
                raise ValueError(f"items[{index}].evidence 必须是非空字符串")
            if len(evidence_text) > 120:
                audit["trimmed_symptoms"].append(symptom)
                evidence_text = evidence_text[:120]
            evidence[symptom] = evidence_text.strip()

    normalised = {"symptoms": result}
    if require_evidence:
        normalised["analysis"] = " ".join(
            f"{symptom}：{evidence[symptom]}" for symptom in result if symptom in evidence
        )
    return normalised, audit


def call_llm_api(
    api_url: str,
    api_key: str,
    prompt: str,
    model: str,
    max_retries: int = 2,
    retry_delay: float = 1.0,
    temperature: float = 0.2,
    max_tokens: Optional[int] = None,
    response_schema: Optional[Dict] = None,
    standard_symptoms: Optional[List[str]] = None,
    require_analysis: bool = False,
    allow_reasoning_prefix: bool = False,
    require_think_tags: bool = False,
    output_validator=None,
    trace=None,
) -> Optional[Dict]:
    """按固定的重试与校验协议调用API端点。"""
    if not api_url or not api_url.strip():
        raise ValueError("api_url is required")
    if not api_key or not api_key.strip():
        raise ValueError("api_key is required")
    if not model or not model.strip():
        raise ValueError("model is required")
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    if retry_delay < 0:
        raise ValueError("retry_delay must be non-negative")
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0 so retries can produce a fresh decoding")
    if not standard_symptoms and output_validator is None:
        raise ValueError("standard_symptoms or output_validator is required")

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    if max_tokens is None:
        try:
            max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "2048"))
        except ValueError as exc:
            raise ValueError("LLM_MAX_TOKENS must be an integer") from exc
    elif not isinstance(max_tokens, int):
        raise ValueError("max_tokens must be an integer")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

    response_format = os.environ.get("LLM_RESPONSE_FORMAT", "json_schema").lower()
    if response_format not in {"none", "json_object", "json_schema"}:
        raise ValueError("LLM_RESPONSE_FORMAT must be none, json_object, or json_schema")
    if allow_reasoning_prefix:
        # JSON Schema与JSON mode会拒绝最终对象之前的分析前缀。
        # COT在提取出最终JSON后于本地校验。
        response_format = "none"

    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format == "json_object":
        data["response_format"] = {"type": "json_object"}
    elif response_format == "json_schema":
        if response_schema is None:
            raise ValueError("response_schema is required when LLM_RESPONSE_FORMAT=json_schema")
        data["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "symptom_status",
                "strict": True,
                "schema": response_schema,
            },
        }
    total_attempts = max_retries + 1
    retry_reasons = []

    for attempt in range(total_attempts):
        response = None
        response_payload = None
        content = None
        try:
            started = time.perf_counter()
            try:
                response = requests.post(api_url, headers=headers, json=data, timeout=120)
            except requests.RequestException as exc:
                if trace is not None:
                    trace({"attempt": attempt + 1, "request": data, "response": None,
                           "error": str(exc), "elapsed_seconds": time.perf_counter() - started})
                raise
            response_payload = None
            try:
                response_payload = response.json()
            except ValueError:
                pass
            if trace is not None:
                trace({"attempt": attempt + 1, "request": data,
                       "response": response_payload if response_payload is not None else response.text,
                       "http_status": response.status_code,
                       "elapsed_seconds": time.perf_counter() - started})

            if response.status_code != 200:
                message = f"API request failed with HTTP {response.status_code}: {response.text}"
                if response.status_code in {408, 409, 425, 429} or response.status_code >= 500:
                    raise RetryableLLMError(message, retry_after=_retry_after_seconds(response))
                raise NonRetryableLLMError(message)
            if not isinstance(response_payload, dict):
                raise RetryableLLMError("API response is not a JSON object")
            choices = response_payload.get("choices")
            if not isinstance(choices, list) or not choices:
                raise RetryableLLMError("API response does not contain choices")
            choice = choices[0]
            content = choice.get("message", {}).get("content")
            if not isinstance(content, str):
                raise RetryableLLMError("API response does not contain string model content")

            finish_reason = choice.get("finish_reason")
            if finish_reason == "length":
                raise RetryableLLMError(
                    f"model output reached max_tokens={max_tokens} and was truncated"
                )

            parsed, repaired, reasoning = parse_llm_json(
                content,
                return_repaired=True,
                return_metadata=True,
                require_think_tags=require_think_tags,
            )
            normalised, audit = (
                output_validator(parsed) if output_validator is not None
                else _normalise_output(parsed, standard_symptoms, False)
            )
            if require_analysis:
                reasoning = reasoning.strip()
                if not reasoning and isinstance(parsed.get("analysis"), str):
                    reasoning = parsed["analysis"].strip()
                if not reasoning:
                    raise ValueError("COT 响应缺少最终 JSON 前的分析过程")
                if len(reasoning) > 4000:
                    reasoning = reasoning[:4000].rstrip()
                    audit["reasoning_trimmed"] = True
                normalised["analysis"] = reasoning
            audit.update({
                "repaired": repaired,
                "finish_reason": finish_reason,
                "response_format": response_format,
                "max_tokens": max_tokens,
                "reasoning_prefix": bool(require_analysis),
                "think_tags": bool(require_think_tags),
                "attempts": attempt + 1,
                "retry_count": attempt,
                "retry_reasons": list(retry_reasons),
            })
            normalised["_audit"] = audit
            return normalised

        except ValueError as exc:
            reason = f"response validation failed: {exc}"
            retry_reasons.append({"attempt": attempt + 1, "reason": reason})
            if attempt < max_retries:
                if output_validator is not None and isinstance(content, str):
                    data["messages"].extend([
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": (
                            "上一次响应未通过本地格式或原文一致性校验：\n" + str(exc)
                            + "\n请只修正校验指出的问题，按原输出协议重新给出本阶段的完整结果。"
                            "仍然只依据本阶段给出的输入：items 数组必须与输入行数一一对应，"
                            "抽取出的片段必须逐字摘自它所在的那一行，不得补入其他行才有的词或改写原文。"
                        )},
                    ])
                time.sleep(_retry_delay_seconds(exc, attempt, retry_delay))
                continue
            raise NonRetryableFormatError(
                f"no valid response after {total_attempts} attempts: {exc}"
            ) from exc
        except (RetryableLLMError, requests.RequestException) as exc:
            reason = str(exc)
            retry_reasons.append({"attempt": attempt + 1, "reason": reason})
            if attempt < max_retries:
                time.sleep(_retry_delay_seconds(exc, attempt, retry_delay))
                continue
            raise RuntimeError(
                f"no valid response after {total_attempts} attempts: {exc}"
            ) from exc

    raise RuntimeError(f"no valid response after {total_attempts} attempts")


def predict_symptoms(
    dialogue_data: Dict,
    api_url: str,
    api_key: str,
    model: str,
    strategy: str = "few_shot",
    max_retries: int = 2,
    retry_delay: float = 1.0,
    temperature: float = 0.2,
    mapping_path: str = None,
    dataset: str = None,
    trace=None,
) -> SymptomStatus:
    if strategy not in STRATEGY_MAX_TOKENS:
        raise ValueError(f"未知的策略：{strategy}。可选值：{list(STRATEGY_MAX_TOKENS)}")
    spec = get_dataset(dataset)
    mapping_path = mapping_path or mappings_path(spec)
    symptoms = load_standard_symptoms(mapping_path)
    prompt = get_prompt(
        strategy=strategy,
        dialogue_text=format_dialogue(dialogue_data),
        symptom_list=symptoms,
        dataset=spec.dataset_id,
    )
    response_schema = build_response_schema(symptom_list=symptoms)
    response = call_llm_api(
        api_url,
        api_key,
        prompt,
        model,
        max_retries,
        retry_delay,
        temperature,
        max_tokens=STRATEGY_MAX_TOKENS[strategy],
        response_schema=response_schema,
        standard_symptoms=symptoms,
        require_analysis=(strategy in COT_STRATEGIES),
        allow_reasoning_prefix=(strategy in COT_STRATEGIES),
        require_think_tags=(strategy in COT_STRATEGIES),
        trace=(lambda record: trace("direct", record)) if trace is not None else None,
    ) or {"symptoms": {}}
    audit = response.pop("_audit", {})
    response["audit"] = audit
    return SymptomStatus(**response)
