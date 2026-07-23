#!/usr/bin/env python3
"""Generate structure-and-plan SFT annotations for Vietnamese source records.

The source file is data/vietnamese/master_data.jsonl and remains unchanged.
This script calls an OpenAI-compatible endpoint and writes resumable completed
records to data/vietnamese/master_dataset.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

from openai import AsyncOpenAI


DEFAULT_BASE_URL = os.getenv(
    "API_BASE_URL",
    "https://text-sum-qwen14b-runai-text-sum.runai-inference.cyberspace.vn/v1",
)
DEFAULT_MODEL = os.getenv("MODEL_NAME", "Qwen3-14B-Instruct")
REQUEST_TIMEOUT = 180.0

STYLE_CONFIG = {
    "news": {
        "style_id": 0,
        "style_key": "báo_chí",
        "display": "Báo chí",
        "structure": "Tiêu điểm | Bối cảnh | Chi tiết",
        "labels": ("Tiêu điểm", "Bối cảnh", "Chi tiết"),
    },
    "scientific": {
        "style_id": 1,
        "style_key": "khoa_học",
        "display": "Khoa học",
        "structure": "Vấn đề | Phân tích | Kết luận",
        "labels": ("Vấn đề", "Phân tích", "Kết luận"),
    },
    "political": {
        "style_id": 2,
        "style_key": "chính_luận",
        "display": "Chính luận",
        "structure": "Luận điểm | Luận cứ | Luận kết",
        "labels": ("Luận điểm", "Luận cứ", "Luận kết"),
    },
    "administrative": {
        "style_id": 3,
        "style_key": "hành_chính",
        "display": "Hành chính",
        "structure": "Căn cứ | Quyết nghị | Thi hành",
        "labels": ("Căn cứ", "Quyết nghị", "Thi hành"),
    },
}

SYSTEM_MESSAGE = (
    "Bạn là chuyên gia tạo dữ liệu huấn luyện tóm tắt tiếng Việt. "
    "Bạn phải giữ nguyên sự thật trong nguồn và tuân thủ đúng cấu trúc được giao."
)


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
    return records


def append_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_base_url(url: str) -> str:
    url = url.rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


def strip_model_wrappers(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^\x60\x60\x60(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\x60\x60\x60$", "", text)
    return text.strip()


def parse_json_response(text: str) -> dict:
    text = strip_model_wrappers(text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("Model did not return a JSON object")
        value = json.loads(match.group())
    if not isinstance(value, dict):
        raise ValueError("Model response must be one JSON object")
    return value


def validate_source(records: list[dict]) -> None:
    seen = set()
    for index, record in enumerate(records):
        required = {"text", "style", "style_id", "source"}
        missing = required - record.keys()
        if missing:
            raise ValueError(f"Source row {index} is missing {sorted(missing)}")
        style = record["style"]
        config = STYLE_CONFIG.get(style)
        if config is None or record["style_id"] != config["style_id"]:
            raise ValueError(f"Source row {index} has an invalid style/style_id pair")
        text = record["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Source row {index} has empty text")
        key = " ".join(text.casefold().split())
        if key in seen:
            raise ValueError(f"Source row {index} duplicates an earlier text")
        seen.add(key)


def generation_prompt(record: dict) -> str:
    config = STYLE_CONFIG[record["style"]]
    labels = config["labels"]
    return f"""Tạo kế hoạch trích xuất và bản tóm tắt cho văn bản nguồn.

Nhãn đã được xác định, không phân loại lại:
- Văn phong: {config['display']}
- Cấu trúc: {config['structure']}

Yêu cầu:
1. Chọn 2-3 câu then chốt nguyên văn hoặc sát nghĩa, đặt trong <plan>.
2. Viết tóm tắt trung thành, cô đọng, không thêm thông tin ngoài nguồn.
3. Tóm tắt phải dùng đủ ba nhãn theo đúng thứ tự:
   [{labels[0]}], [{labels[1]}], [{labels[2]}].
4. Chỉ trả về một đối tượng JSON, không Markdown hoặc giải thích.

Định dạng:
{{
  "key_sentences": "<plan>\\n1. ...\\n2. ...\\n</plan>",
  "abstractive_summary": "<summary>\\n[{labels[0]}]: ...\\n[{labels[1]}]: ...\\n[{labels[2]}]: ...\\n</summary>"
}}

Văn bản nguồn:
{record['text']}"""


def validate_generation(value: dict, style: str) -> tuple[str, str]:
    plan = value.get("key_sentences")
    summary = value.get("abstractive_summary")
    plan_match = (
        re.search(r"<plan>\s*(.*?)\s*</plan>", plan, flags=re.DOTALL)
        if isinstance(plan, str)
        else None
    )
    if not plan_match or not plan_match.group(1).strip():
        raise ValueError("key_sentences must contain a non-empty <plan> block")
    summary_match = (
        re.search(r"<summary>\s*(.*?)\s*</summary>", summary, flags=re.DOTALL)
        if isinstance(summary, str)
        else None
    )
    if not summary_match or not summary_match.group(1).strip():
        raise ValueError("abstractive_summary must contain a <summary> block")

    positions = []
    for label in STYLE_CONFIG[style]["labels"]:
        match = re.search(rf"\[{re.escape(label)}\]\s*:", summary)
        if not match:
            raise ValueError(f"Summary is missing [{label}]")
        positions.append(match.start())
    if positions != sorted(positions):
        raise ValueError("Summary structure labels are out of order")
    return plan.strip(), summary.strip()


async def call_model(
    client: AsyncOpenAI,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    retries: int,
) -> dict:
    last_error = None
    for attempt in range(retries):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_MESSAGE},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                top_p=0.9,
                max_tokens=max_tokens,
            )
            return parse_json_response(response.choices[0].message.content or "")
        except Exception as error:
            last_error = error
            if attempt + 1 < retries:
                await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"{model} failed after {retries} attempts: {last_error}")


async def process_record(
    record: dict,
    client: AsyncOpenAI,
    args: argparse.Namespace,
    semaphore: asyncio.Semaphore,
) -> dict:
    async with semaphore:
        last_error = None
        for attempt in range(args.retries):
            try:
                value = await call_model(
                    client,
                    args.model,
                    generation_prompt(record),
                    max_tokens=args.max_tokens,
                    retries=1,
                )
                plan, summary = validate_generation(value, record["style"])
                break
            except Exception as error:
                last_error = error
                if attempt + 1 < args.retries:
                    await asyncio.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"Invalid generation: {last_error}")

        config = STYLE_CONFIG[record["style"]]
        return {
            "source_text": record["text"],
            "style_id": config["style_id"],
            "origin_style": config["display"],
            "style_key": config["style_key"],
            "domain": record["source"],
            "group": record.get("group"),
            "target_structure": config["structure"],
            "key_sentences": plan,
            "abstractive_summary": summary,
            "reference": record.get("reference"),
            "reference_source": record.get("reference_source"),
            "target_len": record.get("target_len"),
            "generation_model": args.model,
        }


def validate_completed_prefix(source: list[dict], completed: list[dict]) -> None:
    if len(completed) > len(source):
        raise ValueError("Output contains more records than the source")
    for index, output in enumerate(completed):
        if output.get("source_text") != source[index].get("text"):
            raise ValueError(
                f"Existing output diverges from source at row {index}; "
                "use --overwrite to regenerate it"
            )


async def run(args: argparse.Namespace) -> None:
    source = read_jsonl(args.input)
    validate_source(source)
    if args.limit is not None:
        source = source[: args.limit]

    if args.overwrite:
        args.output.unlink(missing_ok=True)
    completed = read_jsonl(args.output) if args.output.exists() else []
    validate_completed_prefix(source, completed)
    if len(completed) == len(source):
        print(f"Already complete: {args.output} ({len(completed)} records)")
        return

    client = AsyncOpenAI(
        api_key=os.getenv(args.api_key_env, "EMPTY"),
        base_url=normalize_base_url(args.base_url),
        timeout=REQUEST_TIMEOUT,
    )
    semaphore = asyncio.Semaphore(args.concurrency)

    print(f"Input: {args.input} ({len(source)} records)")
    print(f"Output: {args.output}")
    print(f"Resume from row: {len(completed)}")
    print(f"Model: {args.model} @ {normalize_base_url(args.base_url)}")

    try:
        for start in range(len(completed), len(source), args.batch_size):
            batch = source[start : start + args.batch_size]
            outcomes = await asyncio.gather(
                *[
                    process_record(record, client, args, semaphore)
                    for record in batch
                ],
                return_exceptions=True,
            )
            errors = [result for result in outcomes if isinstance(result, Exception)]
            if errors:
                raise RuntimeError(
                    f"Batch {start + 1}-{start + len(batch)} failed; "
                    f"nothing was written. First error: {errors[0]}"
                )
            append_jsonl(args.output, outcomes)
            print(f"Completed {start + len(batch)}/{len(source)}", flush=True)
    finally:
        await client.close()

    print(f"Saved {len(source)} structure records to {args.output}")


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "data" / "vietnamese" / "master_data.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "data" / "vietnamese" / "master_dataset.jsonl",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key-env", default="QWEN_API_KEY")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
