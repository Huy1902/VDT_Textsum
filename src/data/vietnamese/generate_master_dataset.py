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


FPT_BASE_URL = os.getenv("FPT_BASE_URL", "https://mkp-api.fptcloud.jp")
FPT_MODEL = os.getenv("FPT_MODEL", "DeepSeek-V4-Flash")
MAX_TOKENS = 1024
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
    "Bạn phải giữ nguyên sự thật trong nguồn và tuân thủ đúng cấu trúc được giao. "
    "Trả về JSON ngay lập tức, không trình bày suy luận."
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


def strip_model_wrappers(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^\x60\x60\x60(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\x60\x60\x60$", "", text)
    return text.strip()


def parse_json_response(text: str) -> dict:
    raw_text = text
    text = strip_model_wrappers(text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            preview = " ".join(raw_text.split())[:400]
            raise ValueError(
                "Model did not return a JSON object "
                f"(response_chars={len(raw_text)}, preview={preview!r})"
            )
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
1. Chọn 2-3 câu then chốt nguyên văn hoặc sát nghĩa.
2. Viết tóm tắt trung thành, cô đọng, không thêm thông tin ngoài nguồn.
3. Tóm tắt phải dùng đủ ba nhãn theo đúng thứ tự:
   [{labels[0]}], [{labels[1]}], [{labels[2]}].
4. Chỉ trả về một đối tượng JSON, không Markdown hoặc giải thích.
5. Các lỗi sai cần tránh khi tóm tắt

    Văn bản chính luận:
    - Làm mất luận đề
    - Trung tính hóa quá mức
    - Khái quát thành lời sáo rỗng
    - Quy kết mạnh hơn nguồn
    - Bỏ mất mạch phản bác
    - Không có đường dây lý lẽ
    - Sai thuật ngữ, cụm từ chỉ đạo, chủ trương
    Đặc biệt: mất đối tượng ca ngợi, phê phán, trung tính hóa lập trường, bỏ khía cạnh được khen, cáo buộc cụ thể, chỉ có danh sách luận cứ mà không có cấu trúc lập luận, bỏ lời kêu gọi.

    Văn bản khoa học:
    - Dùng thuật ngữ không nhất quán
    - Biến giả thuyết thành kết luận
    - Biến tương quan thành nhân quả
    - Bỏ qua điều kiện, phương pháp
    - Gộp kết quả và diễn giải
    - Sai thuật ngữ

    Văn bản báo chí:
    - Không làm nổi bật sự kiện mới
    - Không rõ mốc thời gian, địa điểm
    - Không phân biệt sự kiện với phát ngôn
    - Trộn những sự kiện thành 1
    - Chọn chi tiết gây sốc thay cho chi tiết quan trọng
    - Lầm bối cảnh thành tin mới
    Đặc biệt: sai sắc thái (vui nhộn -> khô khan, giảm sức hấp dẫn)

    Văn bản hành chính:
    - Đại từ mơ hồ
    - Không rõ chủ thể
    - Sai quyền, nghĩa vụ
    - Sai thuật ngữ
    - Từ ngữ không nhất quán
    - Thiếu ngoại lệ

Định dạng JSON ngắn gọn:
{{
  "plan": ["câu 1", "câu 2"],
  "summary": {{
    "{labels[0]}": "nội dung",
    "{labels[1]}": "nội dung",
    "{labels[2]}": "nội dung"
  }}
}}

Văn bản nguồn:
{record['text']}"""


def validate_generation(value: dict, style: str) -> tuple[str, str]:
    labels = STYLE_CONFIG[style]["labels"]
    plan = value.get("plan", value.get("key_sentences"))
    if isinstance(plan, list):
        if not 2 <= len(plan) <= 3 or not all(
            isinstance(sentence, str) and sentence.strip() for sentence in plan
        ):
            raise ValueError("plan must contain 2-3 non-empty sentences")
        plan = "<plan>\n" + "\n".join(
            f"{index}. {sentence.strip()}"
            for index, sentence in enumerate(plan, 1)
        ) + "\n</plan>"
    plan_match = (
        re.search(r"<plan>\s*(.*?)\s*</plan>", plan, flags=re.DOTALL)
        if isinstance(plan, str)
        else None
    )
    if not plan_match or not plan_match.group(1).strip():
        raise ValueError("key_sentences must contain a non-empty <plan> block")
    summary = value.get("summary", value.get("abstractive_summary"))
    if isinstance(summary, dict):
        missing = [
            label
            for label in labels
            if not isinstance(summary.get(label), str) or not summary[label].strip()
        ]
        if missing:
            raise ValueError(f"summary is missing non-empty labels: {missing}")
        summary = "<summary>\n" + "\n".join(
            f"[{label}]: {summary[label].strip()}" for label in labels
        ) + "\n</summary>"
    summary_match = (
        re.search(r"<summary>\s*(.*?)\s*</summary>", summary, flags=re.DOTALL)
        if isinstance(summary, str)
        else None
    )
    if not summary_match or not summary_match.group(1).strip():
        raise ValueError("abstractive_summary must contain a <summary> block")

    positions = []
    for label in labels:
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
) -> dict:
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
    choice = response.choices[0]
    try:
        return parse_json_response(choice.message.content or "")
    except ValueError as error:
        reasoning = getattr(choice.message, "reasoning_content", None) or ""
        raise ValueError(
            f"{error}; finish_reason={choice.finish_reason!r}; "
            f"reasoning_chars={len(reasoning)}"
        ) from error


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
                )
                plan, summary = validate_generation(value, record["style"])
                break
            except Exception as error:
                last_error = error
                if attempt + 1 < args.retries:
                    await asyncio.sleep(2 ** attempt)
        else:
            raise RuntimeError(
                f"Invalid generation after {args.retries} attempts: {last_error}"
            )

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

    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise RuntimeError(
            f"Missing FPT credential: set {args.api_key_env} before generation"
        )
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=args.base_url.rstrip("/"),
        timeout=REQUEST_TIMEOUT,
    )
    semaphore = asyncio.Semaphore(args.concurrency)

    print(f"Input: {args.input} ({len(source)} records)")
    print(f"Output: {args.output}")
    print(f"Resume from row: {len(completed)}")
    print(f"Model: {args.model} @ {args.base_url.rstrip('/')}")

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
    parser.add_argument("--base-url", default=FPT_BASE_URL)
    parser.add_argument("--model", default=FPT_MODEL)
    parser.add_argument("--api-key-env", default="FPT_KEY")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
