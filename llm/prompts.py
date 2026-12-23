import json

from configs.datasets import get_dataset


def annotation_contract(dataset=None):
    """标注口径说明；数据集名取自注册表，避免写死某一个语料。"""
    return f"""这是 {get_dataset(dataset).prompt_label} 的对话级症状状态标注任务，不是临床诊断任务。
金标准由整段对话中各个 turn 的 symptom_norm 和 symptom_type 聚合得到，因此：
1. 患者和医生的发言都要检查；医生提问、回答、诊断、解释、建议和条件句中的标准化症状也可能是目标提及。
2. 目标是复现对话中的标准化提及，不要限制为患者明确声称的当前症状，也不要因为医学常识、药物名称或疾病名称自行增加对话没有表达的症状。
3. 将口语表达归一化为词表中的标准名，例如“鼻涕”对应“鼻流涕”，“肚脐周围疼”对应“腹痛”，“气喘吁吁”对应“气喘”，“咳嗽有痰”对应“痰”。
4. 目标是复现本语料对各处症状提及的标注。患者、医生、家属或其他对象的发言都应依据对话证据判断；说话人身份、问句形式、否定词或诊断语境单独都不能决定状态。对条件、可能性、提问及其后续回答，应结合上下文和下方训练集示例。
5. 只输出对话有证据支持的标准化概念；不要从诊断、药物或医学常识扩展出未表达的其他概念。每个标准名在对话级输出中最多出现一次。"""


STATUS_RULES = """状态码只能使用以下三种字符串：
- "0"：对话明确表达该概念不存在、否认或未发生。
- "1"：对话明确表达该概念存在、发生、被确认或作为当前情况陈述。
- "2"：提及状态无法从语料给定的标注口径和对话上下文中确定。

判定细则：
1. 本任务复现数据集的标注，不推断患者真实病情；说话人身份或句式本身不决定状态。
2. 结合整段对话判断否定、肯定、条件、可能性、提问及回答；不要孤立套用同句优先级或跨句聚合规则。
3. 数值和口语表达按对应数据集的训练示例规范化；不得凭医学常识创造症状。
4. 对同一症状的不同提及分别判断，最终对话级输出按对应任务指令处理。"""


def anti_inference_rules(dataset=None, vocab_count=None):
    spec = get_dataset(dataset)
    return f"""反向推断和近义词边界：
1. 词表不是候选症状清单。先从对话中找到有直接文字或明确同义表达支持的概念，再从词表中规范化；不要逐项扫描 {vocab_count or spec.symptom_count} 个词表条目来补充“可能相关”的概念。
2. 疾病层级、病因和相关概念不能互相推导。例如“支气管炎”不自动增加“支气管肺炎”“肺炎”“气管炎”或“肺部感染”；“感染”不自动增加“病毒感染”“细菌感染”或“呼吸道感染”；“积食”不自动替换或增加“消化不良”。
3. 表面相近的词也不能直接替换： “大便干燥”不等于“便秘”；“稀便”“腹泻”和“大便性状异常”只有在对话证据满足各自概念时才分别输出；“舌苔特别厚”不自动规范为“舌苔发白”或“舌苔厚黄”。
4. “咳嗽”不自动推出“痰”，“痰”或“咳痰”也不自动推出“咳嗽”；只有对话明确表达相应概念时才输出一个或多个标准名。
5. 医生诊断、解释或治疗语境中的概念可以是目标，但说话人和语境本身不能自动决定状态；明确诊断或当前情况可为 1，可能性、条件句、单纯提问或未解决的解释通常为 2。"""


def system_prompt(dataset=None, vocab_count=None):
    return f"""你是 {get_dataset(dataset).prompt_label} 医疗对话的标准化症状状态标注助手。

你的目标是复现数据集的对话级 symptom -> status 标注，而不是给患者做医学诊断。

{annotation_contract(dataset)}

{STATUS_RULES}

{anti_inference_rules(dataset, vocab_count)}

输出要求：只输出一个合法 JSON 对象，根对象只能包含 "items" 字段。"items" 是数组，每个条目只能包含 "symptom" 和 "status"；"symptom" 必须是词表中的标准化症状名，"status" 必须是 "0"、"1" 或 "2"。如果没有可输出症状，返回 {{"items": []}}。不要输出 Markdown、解释、Schema 定义或额外字段。"""


def cot_system_prompt(dataset=None, vocab_count=None):
    return f"""你是 {get_dataset(dataset).prompt_label} 医疗对话的标准化症状状态标注助手，采用受约束的分步分析模式。

你的目标是复现数据集的对话级 symptom -> status 标注，而不是给患者做医学诊断。

{annotation_contract(dataset)}

{anti_inference_rules(dataset, vocab_count)}

建议参考以下步骤完成任务：
1. 候选筛选：检查所有说话人的标准化症状提及，包括口语同义表达、医生诊断和条件性提及；不要从药物或医学常识扩展候选。
2. 证据定位：区分患者、医生、家属/他人、否定、肯定、诊断、可能性和条件表达。
3. 状态判断：按照下面的状态规则判断；概念被提及但对象或真假不确定时使用 "2"。
4. 词表核对：将口语表达映射到词表中的标准名，删除重复项和没有对话依据的候选项。
5. 输出准备：确认每个标准名只出现一次，然后输出唯一的最终 JSON 对象。

输出必须遵守以下协议，且只能有一对标签：
<think>
候选概念、证据和规范化结果
状态判断结果
输出检查结果
</think>
{{"items": [{{"symptom": "标准化症状名称", "status": "0"}}]}}

标签内只输出与当前对话有关的简短分析，尽量不超过 300 个中文字符；不得逐句复述对话、输出完整词表或进行长篇自由联想。闭合 </think> 后必须直接输出最终 JSON，只允许有空白字符作为间隔。最终 JSON 是唯一用于评分的内容。

{STATUS_RULES}

最终 JSON 的根对象只能包含 "items" 字段；每个条目只能包含 "symptom" 和 "status"，不得把分析过程放入 JSON。"""


def few_shot_examples(dataset=None):
    from llm.prompt_examples import format_direct_examples

    return "下面的固定示例来自对应语料的训练划分，只用于展示标注方式；不要复制示例内容。\n\n" + format_direct_examples(get_dataset(dataset).dataset_id)


def cot_examples(dataset=None):
    return few_shot_examples(dataset)


MAIN_TEMPLATE = """当前任务只能使用下面的医患对话；示例只用于学习标注口径，不能复制示例中的症状。

===== 当前对话开始 =====
{dialogue_text}
===== 当前对话结束 =====

完整标准化症状词表（共 {symptom_count} 个；只允许从这里输出症状名）：
{symptom_list}

候选边界：词表不是候选列表。只保留对话直接表达或有明确同义证据支持的概念，不要从疾病、病因、药物、治疗建议或医学常识扩展相关概念。

JSON 结构：
{output_format}

{instruction}
"""


def _symptom_str(symptom_list):
    # 紧凑的JSON数组既能完整呈现所有标准词，又减少prompt噪声。
    # 模型仍须从该列表中逐字复制名称。
    return json.dumps(list(symptom_list), ensure_ascii=False)


def _main_prompt(dialogue_text, symptom_list, instruction, output_format):
    return MAIN_TEMPLATE.format(
        dialogue_text=dialogue_text,
        symptom_list=_symptom_str(symptom_list),
        symptom_count=len(symptom_list),
        output_format=output_format,
        instruction=instruction,
    )


def _standard_output_format():
    return '{"items": [{"symptom": "标准化症状名称", "status": "0"}]}'


def build_zero_shot(dialogue_text, symptom_list, schema=None, dataset=None, **_):
    return system_prompt(dataset, len(symptom_list)) + "\n\n" + _main_prompt(
        dialogue_text,
        symptom_list,
        "请先完成候选筛选、规范化和状态判断，只保留对话证据直接支持的概念，然后只输出符合上述结构的 JSON 对象，不要添加 evidence、analysis 或任何其他字段。",
        _standard_output_format(),
    )


def build_few_shot(dialogue_text, symptom_list, schema=None, dataset=None, **_):
    return system_prompt(dataset, len(symptom_list)) + "\n\n" + few_shot_examples(dataset) + "\n\n" + _main_prompt(
        dialogue_text,
        symptom_list,
        "请参考示例中的标注口径，完成候选筛选、规范化和状态判断；遇到相关疾病、病因、治疗或近义词时严格遵守反向推断边界，只输出有对话证据支持的概念，然后只输出符合上述结构的 JSON 对象，不要添加 evidence、analysis 或任何其他字段。",
        _standard_output_format(),
    )


def build_cot(dialogue_text, symptom_list, schema=None, dataset=None, **_):
    return cot_system_prompt(dataset, len(symptom_list)) + "\n\n" + _main_prompt(
        dialogue_text,
        symptom_list,
        "请严格输出一对 <think> 和 </think> 标签；在标签内只写不超过约 300 个中文字符的候选、规范化、证据和状态判断，不要逐句复述或列出词表。闭合标签后直接输出最终 JSON；最终 JSON 只能包含 items，以及 symptom 和 status 字段。",
        _standard_output_format(),
    )


def build_cot_few_shot(dialogue_text, symptom_list, schema=None, dataset=None, **_):
    return cot_system_prompt(dataset, len(symptom_list)) + "\n\n" + cot_examples(dataset) + "\n\n" + _main_prompt(
        dialogue_text,
        symptom_list,
        "请严格输出一对 <think> 和 </think> 标签；在标签内只写不超过约 300 个中文字符的候选、规范化、证据和状态判断，不要逐句复述或列出词表。闭合标签后直接输出最终 JSON；最终 JSON 只能包含 items，以及 symptom 和 status 字段。",
        _standard_output_format(),
    )


STRATEGIES = {
    "zero_shot": build_zero_shot,
    "few_shot": build_few_shot,
    "cot": build_cot,
    "cot_few_shot": build_cot_few_shot,
}


def get_prompt(strategy, dialogue_text, symptom_list, schema=None, dataset=None):
    if strategy not in STRATEGIES:
        raise ValueError(f"未知的策略：{strategy}。可选值：{list(STRATEGIES.keys())}")
    return STRATEGIES[strategy](
        dialogue_text=dialogue_text,
        symptom_list=symptom_list,
        schema=schema,
        dataset=dataset,
    )


STAGE_STATUS_CODES = """状态码只有三个字符串：
- "0"：该处表达的概念不存在、被否认或未发生。
- "1"：该处表达的概念存在、发生或被确认为当前情况。
- "2"：仅凭这段上下文无法确定该处概念是否存在。"""


def _stage_demonstrations(stage, strategy, dataset):
    if strategy not in {"few_shot", "cot_few_shot"}:
        return ""
    from llm.prompt_examples import format_stage_examples

    return ("训练集示例，只示范本阶段的输入输出格式和判定口径，不要复制示例内容：\n"
            + format_stage_examples(dataset, stage))


def _cot_clause(strategy):
    if strategy not in {"cot", "cot_few_shot"}:
        return ""
    return ("\n输出 JSON 之前先给出且只给出一对 <think>...</think> 标签，标签内用不超过约 120 个"
            "中文字符说明本阶段的判断依据，标签之后只输出 JSON。")


def stage_input_sections(stage, block, symptom_list=None):
    """渲染阶段请求的输入部分。

    每个阶段只携带纯文本行：模型不复述任何标识符，因为其输出数组
    按输入行序对齐。few-shot示例复用本渲染函数，使示例呈现与计分
    请求完全一致的版式。
    """
    if stage == "extraction":
        sentences = [turn["sentence"] for turn in block["sentences"]]
        return f"本组句子（每行一句，共 {len(sentences)} 行）：\n" + "\n".join(sentences)
    if stage == "normalization":
        entities = [item["entity"] for item in block["mentions"]]
        return f"待规范化的原文片段（每行一个，同一字符串只给一次，共 {len(entities)} 行）：\n" + "\n".join(entities)
    lines = [
        (">>" if position == block["target_position"] else "") + turn["speaker"][0] + ":" + turn["sentence"]
        for position, turn in enumerate(block["window"])
    ]
    mentions = [item["entity"] + "|" + item["symptom"] for item in block["mentions"]]
    return "\n".join((
        "上下文（每行一句，按对话顺序排列，行首 >> 标记的是目标句；患 为患者、医 为医生）：",
        "\n".join(lines),
        f"目标句中的提及（每行一个，格式为 原文|标准名，共 {len(mentions)} 行）：",
        "\n".join(mentions),
    ))


def _extraction_prompt(block, strategy, dataset):
    rows = len(block["sentences"])
    return "\n\n".join(part for part in (
        "任务：逐句抽取该行直接表达的症状或身体不适提及。只做原文抽取，不规范化、不判断状态、不做诊断。",
        "抽取规则：\n"
        "1. 每一行独立判断，只依据该行自身的文字，不从其他行补入省略的内容，也不改写用词或词序。\n"
        "2. 每个片段必须是它所在那一行中连续出现的原文，逐字复制；同一行的同一处文字只输出一次。\n"
        f"3. 输出数组的长度必须等于行数 {rows}，第 i 个元素只放第 i 行的提及。\n"
        "4. 患者的陈述和医生的转述都要检查；疾病名、药物名、检查项目、治疗建议，以及单独出现的程度词或部位词都不算症状提及。\n"
        "5. 某一行没有症状提及时，该行对应的位置输出空数组 []。",
        stage_input_sections("extraction", block),
        _stage_demonstrations("extraction", strategy, dataset),
        '输出格式：{"items": [["咳嗽", "痰"], []]}。外层数组第 i 个元素对应第 i 行，'
        "内层数组是该行抽取到的原文片段。根对象只能包含 items，数组元素只能是字符串。" + _cot_clause(strategy),
    ) if part)


def _normalization_prompt(block, symptom_list, strategy, dataset):
    rows = len(block["mentions"])
    return "\n\n".join(part for part in (
        "任务：为每一行已抽取的原文提及选一个标准症状名，按行序只输出标准名。",
        "映射规则：\n"
        "1. 标准名只能逐字取自下面的标准症状词表；词表中没有能对应该提及的概念时，该行输出 JSON null，不能是字符串 \"null\"。\n"
        "2. 只依据该行提及的字面含义，不从疾病、药物、检查项目或医学常识扩展出相关概念。\n"
        f"3. 输出数组的长度必须等于行数 {rows}，逐行对应，不得合并、拆分、删除或新增提及。",
        stage_input_sections("normalization", block),
        f"标准症状词表（共 {len(symptom_list)} 项）：\n" + json.dumps(list(symptom_list), ensure_ascii=False),
        _stage_demonstrations("normalization", strategy, dataset),
        '输出格式：{"items": ["咳嗽", null]}。外层数组第 i 个元素对应第 i 行提及，'
        "取值是标准症状名或 null。根对象只能包含 items。" + _cot_clause(strategy),
    ) if part)


def _status_prompt(block, strategy, dataset):
    rows = len(block["mentions"])
    return "\n\n".join(part for part in (
        "任务：判断目标句中每行提及在该处的状态，按行序只输出状态码。",
        "判定规则：\n"
        "1. 只依据下面给出的这段上下文，不引入外部医学知识，不做临床诊断。\n"
        "2. 说话人身份、问句形式、否定词或诊断语境单独都不能决定状态；结合本段中的回答和指代判断该处提及。\n"
        "3. 每行提及分别判断，不要把同一症状在其他行或其他句子得到的结论复制到此处。\n"
        f"4. 输出数组的长度必须等于提及行数 {rows}，逐行对应，不得合并、拆分、删除或新增。",
        stage_input_sections("status", block),
        STAGE_STATUS_CODES,
        _stage_demonstrations("status", strategy, dataset),
        '输出格式：{"items": ["1", "0"]}。外层数组第 i 个元素对应第 i 行提及，取值只有 "0"、"1"、"2"。'
        "根对象只能包含 items。" + _cot_clause(strategy),
    ) if part)


def get_stage_prompt(stage, block, symptom_list=None, strategy="few_shot", dataset=None):
    """渲染一次BERT式的阶段请求：输入最小化，输出为封闭JSON。"""
    if stage not in {"extraction", "normalization", "status"}:
        raise ValueError("Unknown LLM stage: " + stage)
    if strategy not in STRATEGIES:
        raise ValueError("Unknown prompt strategy: " + strategy)
    if stage == "extraction":
        return _extraction_prompt(block, strategy, dataset)
    if stage == "normalization":
        return _normalization_prompt(block, symptom_list, strategy, dataset)
    return _status_prompt(block, strategy, dataset)


