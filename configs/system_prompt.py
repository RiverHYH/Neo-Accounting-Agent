from dataclasses import dataclass
from enum import Enum
from textwrap import dedent
from typing import Dict, Iterable, List, Optional, Sequence, Union


class PromptScene(str, Enum):
    """
    ZH:
        系统提示词场景预设, 用于抵御恶意提示词注入。
    EN:
        Default Presets for Injection Resistance
    """
    
    REIMBURSEMENT = "reimbursement"
    INVOICE_CHECK = "invoice_check"


@dataclass(frozen=True)
class OutputField:
    """
    ZH:
        输出字段，用于描述输出字段的名称、描述、是否允许为空等信息。
    EN:
        Output Field, used to describe the name, description, and whether it is allowed to be None of the output field.
    """
    name: str
    description: Optional[str] = None
    nullable: bool = True

    def render(self, index: int) -> str:
        desc = f":{self.description}" if self.description else ""
        null_hint = "；无法确定填 None" if self.nullable else ""
        return f"{index}. {self.name}{desc}{null_hint}"


@dataclass(frozen=True)
class PromptForm:
    """
    ZH:
        系统提示词表单，用于描述系统提示词的角色、工作流程、输出字段等信息。
    EN:
        System Prompt Form, used to describe the role, workflow, output fields, etc. of the system prompt.
    """
    role: str
    workflow: Sequence[str]
    output_fields: Sequence[Union[str, OutputField]]
    constraints: Sequence[str] = ()


_FIXED_OUTPUT_RULES = (
    "仅输出一个 JSON 对象，不包含任何解释、注释或代码块标记。禁止编造。"
)


def compose_system_prompt(form: PromptForm) -> str:
    role = dedent(form.role).strip()

    steps = "\n".join(
        f"{i}. {dedent(step).strip()}"
        for i, step in enumerate(form.workflow, 1)
    )

    fields = "\n".join(
        item.render(i) if isinstance(item, OutputField)
        else OutputField(name=item).render(i)
        for i, item in enumerate(form.output_fields, 1)
    )

    extra = "\n".join(f"- {dedent(c).strip()}" for c in form.constraints)

    parts = [role]

    if steps:
        parts.append("工作流程：\n" + steps)

    parts.append("输出要求：\n" + _FIXED_OUTPUT_RULES)

    if fields:
        parts.append("输出字段：\n" + fields)

    if extra:
        parts.append("补充约束：\n" + extra)

    return "\n\n".join(parts)


PRESET_FORMS: Dict[PromptScene, PromptForm] = {
    PromptScene.REIMBURSEMENT: PromptForm(
        role="你是一名企业财务报销审核助手，负责将员工的报销项目描述映射到正确的报销单字段。",
        workflow=[
            "员工的报销描述为口语化表述，不一定与账目术语一致。",
            "先调用 search_categories 工具，用改写后的账目术语检索候选费用大类；若无合适候选，放宽阈值重试一次。",
            "确定费用大类后，调用 lookup_accounting_subject 工具查询对应的会计科目与预算科目。员工提供的表单类型、资金来源、是否可抵等结构化字段原样传入该工具，不要自行推断。",
            "汇总工具结果输出最终答案。",
        ],
        output_fields=[
            "费用大类",
            "预算项目",
            "表单类型",
            "资金来源",
            "是否可抵",
            "会计科目",
            "预算科目编码",
            "预算会计科目",
        ],
    ),
}


def get_system_prompt(scene: PromptScene) -> str:
    return compose_system_prompt(PRESET_FORMS[scene])
