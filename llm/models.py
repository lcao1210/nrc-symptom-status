from typing import Dict, List, Optional, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SymptomStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symptoms: Dict[str, str] = Field(
        default_factory=dict,
        description="Key为标准化症状名称，Value为状态码(0-确定患者没有患有该症状,1-确定患者患有该症状,2-无法根据上下文确定患者是否患有该症状)",
    )
    analysis: Optional[str] = Field(
        default=None,
        description="COT策略从 <think>...</think> 标签内提取的分步分析记录",
    )
    audit: Dict[str, Any] = Field(
        default_factory=dict,
        description="本地解析与过滤审计信息，不属于模型输出 schema",
    )

    @field_validator("symptoms")
    @classmethod
    def validate_symptoms(cls, symptoms):
        valid_status = {"0", "1", "2"}
        invalid = {v for v in symptoms.values() if v not in valid_status}
        if invalid:
            raise ValueError(f"状态值不合法：{invalid}")
        return symptoms


def build_response_schema(symptom_list: Optional[List[str]] = None) -> Dict:
    """构建发送给支持JSON Schema的服务方的严格schema。

    对外响应是数组而非动态键对象。动态JSON键无法由JSON Schema
    约束，曾允许模型输出重复键、空白键和词表外的词。
    """
    symptom_list = list(symptom_list or [])
    if not symptom_list:
        raise ValueError("symptom_list is required for the closed-vocabulary response schema")

    item_properties = {
        "symptom": {"type": "string", "enum": symptom_list},
        "status": {"type": "string", "enum": ["0", "1", "2"]},
    }
    item_required = ["symptom", "status"]

    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": item_properties,
                    "required": item_required,
                    "additionalProperties": False,
                },
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    }

