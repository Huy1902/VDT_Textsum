#!/usr/bin/env python3
"""Shared definitions and data helpers for the 2x2x4 SFT study."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT_DIR = REPO_ROOT / "data" / "vietnamese" / "splits"
DEFAULT_CHECKPOINT_ROOT = REPO_ROOT / "checkpoints" / "sft_study"
DEFAULT_RESULT_ROOT = REPO_ROOT / "artifacts" / "sft_study"

BACKBONES: dict[str, str] = {
    "qwen3-0.6b-base": "Qwen/Qwen3-0.6B-Base",
    "qwen3-0.6b-instruct": "Qwen/Qwen3-0.6B",
    "qwen3-4b-base": "Qwen/Qwen3-4B-Base",
    "qwen3-4b-instruct": "Qwen/Qwen3-4B",
}


@dataclass(frozen=True)
class Experiment:
    experiment_id: str
    input_design: str
    output_target: str

    @property
    def uses_full_pipeline(self) -> bool:
        return self.input_design == "full"

    @property
    def uses_annotations(self) -> bool:
        return self.output_target == "annotated"


EXPERIMENTS: dict[str, Experiment] = {
    "D-N": Experiment("D-N", "direct", "natural"),
    "D-A": Experiment("D-A", "direct", "annotated"),
    "F-N": Experiment("F-N", "full", "natural"),
    "F-A": Experiment("F-A", "full", "annotated"),
}

NATURAL_SYSTEM = (
    "Bạn là một mô hình AI chuyên tóm tắt văn bản tiếng Việt. "
    "Hãy viết một bản tóm tắt tự nhiên, trung thành và cô đọng. "
    "Không xuất XML, Markdown hoặc nhãn cấu trúc."
)
ANNOTATED_SYSTEM = (
    "Bạn là một mô hình AI chuyên tóm tắt văn bản tiếng Việt. "
    "Hãy viết bản tóm tắt trung thành và cô đọng, tuân thủ đúng thứ tự các vai "
    "trò ngữ nghĩa trong cấu trúc được yêu cầu. Đặt mỗi phần trong nhãn vai "
    "dạng [Vai trò]: và bọc toàn bộ đầu ra trong <summary>...</summary>."
)
LEGACY_FULL_NATURAL_SYSTEM = (
    "Bạn là một mô hình AI chuyên tóm tắt văn bản tiếng Việt. "
    "Hãy viết một bản tóm tắt tự nhiên, trung thành và cô đọng từ kế hoạch "
    "và văn bản gốc. Không xuất XML, Markdown hoặc nhãn cấu trúc."
)
LEGACY_FULL_ANNOTATED_SYSTEM = (
    "Bạn là một mô hình AI chuyên tóm tắt văn bản tiếng Việt. "
    "Bạn phải viết bản tóm tắt trừu tượng tuân thủ nghiêm ngặt chuỗi cấu trúc "
    "được yêu cầu, sử dụng thông tin từ bản kế hoạch <plan> và văn bản gốc."
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_SUMMARY_RE = re.compile(r"<summary>(.*?)</summary>", re.DOTALL | re.IGNORECASE)
_ROLE_LINE_RE = re.compile(r"^\s*\[([^\]\n]+)\]\s*:?\s*(.*)$", re.MULTILINE)
_PLAN_RE = re.compile(r"<plan>(.*?)</plan>", re.DOTALL | re.IGNORECASE)


def experiment_matrix() -> list[tuple[str, Experiment]]:
    return [
        (backbone_key, EXPERIMENTS[experiment_id])
        for backbone_key in BACKBONES
        for experiment_id in EXPERIMENTS
    ]


def run_name(backbone_key: str, experiment_id: str) -> str:
    return f"{backbone_key}__{experiment_id.lower()}"


def read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            records.append(value)
    return records


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate_record(record: dict, *, require_targets: bool = True) -> None:
    fields = ["source_text", "origin_style"]
    if require_targets:
        fields += [
            "target_structure",
            "key_sentences",
            "natural_summary",
            "abstractive_summary",
        ]
    missing = [
        field
        for field in fields
        if not isinstance(record.get(field), str) or not record[field].strip()
    ]
    if missing:
        raise ValueError(f"Study row has empty/missing fields: {', '.join(missing)}")


def normalize_plan(plan: str) -> str:
    match = _PLAN_RE.search(plan)
    body = match.group(1) if match else plan
    return f"<plan>\n{body.strip()}\n</plan>"


def build_messages(
    record: dict,
    experiment: Experiment,
    *,
    components: dict | None = None,
    include_target: bool = True,
    prompt_profile: str = "study",
) -> list[dict]:
    """Create the exact train/evaluation prompt for one matrix cell."""
    validate_record(record, require_targets=include_target)
    if prompt_profile not in ("study", "legacy-full"):
        raise ValueError(f"Unknown prompt profile: {prompt_profile}")
    if prompt_profile == "legacy-full" and not experiment.uses_full_pipeline:
        raise ValueError("The legacy-full prompt is defined only for Full experiments")
    if prompt_profile == "legacy-full":
        system = (
            LEGACY_FULL_ANNOTATED_SYSTEM
            if experiment.uses_annotations
            else LEGACY_FULL_NATURAL_SYSTEM
        )
    else:
        system = ANNOTATED_SYSTEM if experiment.uses_annotations else NATURAL_SYSTEM
    style_source = components or record
    style = style_source.get(
        "origin_style", style_source.get("predicted_style", record["origin_style"])
    )
    if not isinstance(style, str) or not style.strip():
        raise ValueError("Prompt requires a non-empty style")
    user_parts = [f"[Văn phong: {style}]"]

    if experiment.uses_full_pipeline:
        source = components or record
        structure = source.get("target_structure", source.get("predicted_structure"))
        evidence = source.get("key_sentences", source.get("predicted_evidence"))
        if not isinstance(structure, str) or not structure.strip():
            raise ValueError("Full-pipeline prompt requires a non-empty structure")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("Full-pipeline prompt requires non-empty extracted evidence")
        user_parts.extend(
            [
                f"[Cấu trúc: {structure.strip()}]",
                normalize_plan(evidence),
            ]
        )

    user_parts.append(f"Văn bản gốc:\n{record['source_text']}")
    if prompt_profile == "legacy-full":
        user_content = (
            f"{user_parts[0]}\n"
            f"{user_parts[1]}\n\n"
            f"{user_parts[2]}\n\n"
            f"{user_parts[3]}"
        )
    else:
        user_content = "\n\n".join(user_parts)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    if include_target:
        target_field = (
            "abstractive_summary" if experiment.uses_annotations else "natural_summary"
        )
        messages.append({"role": "assistant", "content": record[target_field].strip()})
    return messages


def strip_generation_wrappers(text: str) -> str:
    text = _THINK_RE.sub("", text).strip()
    text = re.sub(r"^```(?:\w+)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def summary_body(text: str) -> str:
    text = strip_generation_wrappers(text)
    match = _SUMMARY_RE.search(text)
    return (match.group(1) if match else text).strip()


def role_sections(text: str) -> list[tuple[str, str]]:
    """Parse line-leading [role]: sections from an annotated summary."""
    body = summary_body(text)
    matches = list(_ROLE_LINE_RE.finditer(body))
    sections: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        inline = match.group(2).strip()
        continuation = body[match.end() : end].strip()
        content = " ".join(part for part in (inline, continuation) if part)
        sections.append((normalize_role(match.group(1)), " ".join(content.split())))
    return sections


def normalize_role(role: str) -> str:
    return " ".join(role.casefold().strip().split())


def naturalize(text: str) -> str:
    body = summary_body(text)
    body = _ROLE_LINE_RE.sub(lambda match: match.group(2), body)
    body = re.sub(r"</?[^>]+>", "", body)
    return " ".join(body.split())


def expected_roles(record: dict) -> list[str]:
    sections = role_sections(record["abstractive_summary"])
    if sections:
        return [role for role, _ in sections]
    return [
        normalize_role(role)
        for role in record["target_structure"].split("|")
        if role.strip()
    ]


def experiment_metadata(backbone_key: str, experiment: Experiment) -> dict:
    return {
        "backbone_key": backbone_key,
        "model_id": BACKBONES[backbone_key],
        **asdict(experiment),
    }
