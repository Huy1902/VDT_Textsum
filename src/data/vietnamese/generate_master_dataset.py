#!/usr/bin/env python3
"""Fill functional criteria and missing summaries in ``master_data.jsonl``.

This file runs on the computer that can access the two local OpenAI-compatible
servers. It does not load any raw dataset. Input is produced by
``raw_collect.py`` and output is written incrementally so a stopped run can be
resumed by running the same command again.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

import httpx
from openai import AsyncOpenAI


OSS_MODEL = "gpt-oss-120b"
OSS_HOST = "https://text-sum-gpt-oss-120b-runai-text-sum.runai-inference.cyberspace.vn"
QWEN_MODEL = "Qwen3-14B-Instruct"
QWEN_HOST = "https://text-sum-qwen14b-runai-text-sum.runai-inference.cyberspace.vn"

TEMPERATURE = 0.0
TOP_P = 0.9
MAX_TOKENS = 4096
REQUEST_TIMEOUT = 180.0


CRITERIA = (
    (
        "I1",
        "Nội dung trung tâm có phải là một sự kiện hoặc tình huống cụ thể "
        "gắn với chủ thể, thời gian hoặc địa điểm không?",
    ),
    (
        "I2",
        "Mục đích chính có phải là giải thích hoặc tạo lập tri thức khái quát "
        "bằng khái niệm, dữ liệu, phương pháp hoặc kết quả không?",
    ),
    (
        "I3",
        "Mục đích chính có phải là khẳng định hoặc bảo vệ một lập trường về "
        "vấn đề xã hội hay công cộng không?",
    ),
    (
        "I4",
        "Mục đích chính có phải là thiết lập một quyết định, nhiệm vụ, thủ tục, "
        "quyền, nghĩa vụ hoặc hiệu lực chính thức không?",
    ),
    (
        "P1",
        "Các thông tin hoặc phát ngôn về sự kiện có được quy cho những nguồn "
        "cụ thể không?",
    ),
    (
        "P2",
        "Mức độ chắc chắn của phát biểu có được giới hạn bằng bằng chứng, điều "
        "kiện, giả định hoặc hạn chế không?",
    ),
    (
        "P3",
        "Người viết có trực tiếp đánh giá, thuyết phục, phản bác hoặc kêu gọi "
        "người đọc đồng thuận không?",
    ),
    (
        "P4",
        "Người viết có dùng quyền hạn thể chế để yêu cầu, giao nhiệm vụ, cho "
        "phép, quy định hoặc cấm không?",
    ),
    (
        "T1",
        "Thông tin quan trọng nhất có được đưa lên trước, sau đó mới bổ sung "
        "diễn biến, nguồn và bối cảnh không?",
    ),
    (
        "T2",
        "Văn bản có được tổ chức chủ yếu theo vấn đề–phương pháp–kết quả–kết "
        "luận hoặc khái niệm–giải thích–kết luận không?",
    ),
    (
        "T3",
        "Văn bản có được tổ chức chủ yếu theo luận điểm–lý lẽ–dẫn chứng–phản "
        "bác–kết luận hoặc lời kêu gọi không?",
    ),
    (
        "T4",
        "Văn bản có được tổ chức chủ yếu theo căn cứ–điều khoản–trách nhiệm–"
        "thời hạn–hiệu lực không?",
    ),
)

PROTOTYPES = {
    "news": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    "scientific": [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
    "political": [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
    "administrative": [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def make_vllm_client(host: str, api_key: str) -> AsyncOpenAI:
    """Create a client compatible with the internal vLLM endpoints."""

    return AsyncOpenAI(
        api_key=api_key,
        base_url=f"{host.rstrip('/')}/v1",
        http_client=httpx.AsyncClient(verify=False),
        timeout=REQUEST_TIMEOUT,
    )


def strip_model_wrappers(text: str) -> str:
    """Remove optional reasoning and Markdown wrappers from a response."""

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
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


def annotation_prompt(record: dict) -> str:
    questions = "\n".join(f"{code}. {question}" for code, question in CRITERIA)
    prototype = PROTOTYPES[record["style"]]
    return f"""Nhãn phong cách đã được classifier cung cấp:
- style_id: {record['style_id']}
- style: {record['style']}
- prototype tham khảo: {prototype}

Không phân loại lại và không thay đổi nhãn. Prototype chỉ là mẫu kỳ vọng,
không phải đáp án bắt buộc. Hãy đánh giá thực tế cả 12 tiêu chí trên văn bản.

{questions}

Quy tắc bắt buộc:
1. Trả lời đủ 12 tiêu chí, đúng thứ tự I1-I4, P1-P4, T1-T4.
2. answer chỉ là 0 hoặc 1.
3. answer=0 thì evidence phải là [].
4. answer=1 phải có ít nhất một bằng chứng nguyên văn từ nguồn.
5. start và end là offset Unicode bắt đầu từ 0, theo khoảng
   [start, end), và text phải đúng bằng nguồn[start:end].

Chỉ trả về JSON, không Markdown:
{{
  "criteria": [
    {{
      "criterion_id": "I1",
      "answer": 1,
      "evidence": [
        {{"text": "đoạn nguyên văn", "start": 0, "end": 15}}
      ]
    }}
  ]
}}

Văn bản nguồn (giữ nguyên để tính offset):
{record['text']}"""


def validate_annotation(value: dict, source_text: str) -> list[dict]:
    """Validate all binary answers and exact source spans."""

    rows = value.get("criteria")
    if not isinstance(rows, list) or len(rows) != 12:
        raise ValueError("criteria must contain exactly 12 rows")

    expected_ids = [code for code, _ in CRITERIA]
    if [row.get("criterion_id") for row in rows] != expected_ids:
        raise ValueError(f"criteria must appear in this order: {expected_ids}")

    output = []
    for row, (code, question) in zip(rows, CRITERIA):
        answer = row.get("answer")
        if isinstance(answer, bool):
            answer = int(answer)
        if answer not in (0, 1):
            raise ValueError(f"{code}.answer must be 0 or 1")

        evidence = row.get("evidence")
        if not isinstance(evidence, list):
            raise ValueError(f"{code}.evidence must be a list")
        if answer == 0 and evidence:
            raise ValueError(f"{code}: answer=0 requires empty evidence")
        if answer == 1 and not evidence:
            raise ValueError(f"{code}: answer=1 requires evidence")

        checked_evidence = []
        for span in evidence:
            text = span.get("text")
            start = span.get("start")
            end = span.get("end")
            if not isinstance(text, str) or not text:
                raise ValueError(f"{code}: evidence text is empty")
            if not isinstance(start, int) or not isinstance(end, int):
                raise ValueError(f"{code}: evidence offsets must be integers")
            if start < 0 or end <= start or end > len(source_text):
                raise ValueError(f"{code}: invalid evidence interval [{start}, {end})")
            if source_text[start:end] != text:
                raise ValueError(f"{code}: evidence is not an exact source span")
            checked_evidence.append(
                {"text": text, "start": start, "end": end}
            )

        output.append(
            {
                "criterion_id": code,
                "question": question,
                "answer": answer,
                "evidence": checked_evidence,
            }
        )
    return output


def summary_prompt(record: dict, criteria: list[dict]) -> str:
    positive_evidence = [
        {
            "criterion_id": row["criterion_id"],
            "evidence": [span["text"] for span in row["evidence"]],
        }
        for row in criteria
        if row["answer"] == 1
    ]
    evidence_json = json.dumps(positive_evidence, ensure_ascii=False)
    return f"""Viết một bản tóm tắt tiếng Việt tự nhiên cho văn bản dưới đây.

Yêu cầu:
- Phong cách đầu ra: {record['style']}.
- Độ dài mục tiêu: khoảng {record['target_len']} từ.
- Ưu tiên nội dung trong bằng chứng chức năng đã được xác nhận.
- Không tự thêm thông tin hoặc slot không có trong nguồn.
- Viết thành đoạn văn tự nhiên; không dùng nhãn mục, XML, Markdown hoặc giải thích.
- Trong bảng lỗi bên dưới, chỉ áp dụng phần tương ứng với phong cách đầu ra.

Các lỗi sai cần tránh khi tóm tắt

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

Bằng chứng chức năng:
{evidence_json}

Văn bản nguồn:
{record['text']}"""


async def call_model(
    client: AsyncOpenAI,
    model: str,
    system_message: str,
    user_message: str,
    retries: int = 3,
) -> str:
    """Call one local model with a small retry loop."""

    last_error = None
    for attempt in range(retries):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_message},
                ],
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_tokens=MAX_TOKENS,
            )
            return response.choices[0].message.content or ""
        except Exception as error:  # network/server errors are retried
            last_error = error
            if attempt + 1 < retries:
                await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"{model} failed after {retries} attempts: {last_error}")


async def generate_annotation(
    record: dict,
    client: AsyncOpenAI,
    retries: int = 3,
) -> list[dict]:
    last_error = None
    for attempt in range(retries):
        try:
            raw = await call_model(
                client,
                OSS_MODEL,
                "Bạn là chuyên gia phân tích chức năng văn bản tiếng Việt.",
                annotation_prompt(record),
                retries=1,
            )
            return validate_annotation(parse_json_response(raw), record["text"])
        except Exception as error:
            last_error = error
            if attempt + 1 < retries:
                await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"{OSS_MODEL} annotation failed: {last_error}")


async def generate_summary(record: dict, criteria: list[dict], client: AsyncOpenAI) -> str:
    summary = await call_model(
        client,
        QWEN_MODEL,
        "Bạn là trợ lý tóm tắt văn bản tiếng Việt trung thành và cô đọng.",
        summary_prompt(record, criteria),
    )
    summary = strip_model_wrappers(summary)
    if not summary:
        raise ValueError(f"{QWEN_MODEL} returned an empty summary")
    return summary


async def process_record(
    record: dict,
    oss_client: AsyncOpenAI,
    qwen_client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
) -> dict:
    async with semaphore:
        output = dict(record)
        output["criteria"] = await generate_annotation(output, oss_client)
        output["criteria_model"] = OSS_MODEL

        if not output.get("summary"):
            output["summary"] = await generate_summary(
                output, output["criteria"], qwen_client
            )
            output["summary_source"] = QWEN_MODEL
        else:
            # ViMs/VLSP human references and legal GPT-OSS references are kept.
            output["summary_source"] = output.get("reference_source")

        output["observed_len"] = len(output["summary"].split())
        return output


def validate_input(records: list[dict]) -> None:
    required = {
        "text",
        "style_id",
        "style",
        "summary",
        "target_len",
        "criteria",
    }
    style_ids = {style: index for index, style in enumerate(PROTOTYPES)}
    for index, record in enumerate(records):
        missing = required - record.keys()
        if missing:
            raise ValueError(f"Input row {index} is missing: {sorted(missing)}")
        style = record["style"]
        if style not in style_ids or record["style_id"] != style_ids[style]:
            raise ValueError(f"Input row {index} has an invalid style label")


async def run(args: argparse.Namespace) -> None:
    print(f"Loading input from {args.input} ...", flush=True)
    records = read_jsonl(args.input)
    validate_input(records)
    if args.limit is not None:
        records = records[: args.limit]

    if args.overwrite:
        args.output.unlink(missing_ok=True)
    completed = 0
    if args.output.exists():
        completed = sum(1 for line in args.output.open(encoding="utf-8") if line.strip())
    if completed > len(records):
        raise ValueError("Output contains more rows than the current input")
    if completed == len(records):
        print(f"Already complete: {args.output} ({completed} records)", flush=True)
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    oss_client = make_vllm_client(
        OSS_HOST,
        os.getenv("OSS_API_KEY", "EMPTY"),
    )
    qwen_client = make_vllm_client(
        QWEN_HOST,
        os.getenv("QWEN_API_KEY", "EMPTY"),
    )
    semaphore = asyncio.Semaphore(args.concurrency)

    print(f"Input: {args.input} ({len(records)} records)", flush=True)
    print(f"Resume from row: {completed}", flush=True)
    print(f"Criteria model: {OSS_MODEL} @ {OSS_HOST}", flush=True)
    print(f"Summary model: {QWEN_MODEL} @ {QWEN_HOST}", flush=True)

    for start in range(completed, len(records), args.batch_size):
        batch = records[start : start + args.batch_size]
        batch_end = start + len(batch)
        print(
            f"Processing rows {start + 1}-{batch_end}/{len(records)} ...",
            flush=True,
        )
        finished_in_batch = 0

        def report_task_done(task: asyncio.Task) -> None:
            nonlocal finished_in_batch
            finished_in_batch += 1
            status = "failed" if task.exception() is not None else "done"
            print(
                f"  Batch progress: {finished_in_batch}/{len(batch)} ({status})",
                flush=True,
            )

        tasks = [
            asyncio.create_task(
                process_record(record, oss_client, qwen_client, semaphore)
            )
            for record in batch
        ]
        for task in tasks:
            task.add_done_callback(report_task_done)
        outcomes = await asyncio.gather(
            *tasks,
            return_exceptions=True,
        )
        errors = [value for value in outcomes if isinstance(value, Exception)]
        if errors:
            raise RuntimeError(
                f"Batch starting at row {start} failed; nothing from this batch was "
                f"written. First error: {errors[0]}"
            )

        with args.output.open("a", encoding="utf-8") as file:
            for record in outcomes:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Completed {batch_end}/{len(records)}", flush=True)

    print(f"Saved completed master data to {args.output}", flush=True)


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
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="Process only the first N rows")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the existing output and start again",
    )
    return parser.parse_args()


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
