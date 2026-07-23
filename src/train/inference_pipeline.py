#!/usr/bin/env python3
"""Run the local Classifier -> Functional Extractor -> Abstractor pipeline."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASSIFIER_PATH = (
    REPO_ROOT / "checkpoints" / "classifier" / "xlm-roberta-base" / "final_adapter"
)
DEFAULT_EXTRACTOR_PATH = (
    REPO_ROOT / "checkpoints" / "extractor" / "Qwen2.5-0.5B-Instruct" / "final_adapter"
)
DEFAULT_ABSTRACTOR_PATH = (
    REPO_ROOT / "checkpoints" / "abstractor" / "Qwen2.5-0.5B-Instruct" / "final_adapter"
)

STYLE_TO_ID = {
    "news": 0,
    "scientific": 1,
    "political": 2,
    "administrative": 3,
}
ID_TO_STYLE = {value: key for key, value in STYLE_TO_ID.items()}
PROTOTYPES = {
    "news": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    "scientific": [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
    "political": [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
    "administrative": [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
}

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

SUMMARY_ERROR_GUIDE = """Các lỗi sai cần tránh khi tóm tắt

Văn bản chính luận:
- Làm mất luận đề hoặc trung tính hóa quá mức.
- Khái quát thành lời sáo rỗng hoặc quy kết mạnh hơn nguồn.
- Bỏ mất mạch phản bác, đường dây lý lẽ hoặc lời kêu gọi.
- Sai thuật ngữ, cụm từ chỉ đạo hoặc chủ trương.
- Làm mất đối tượng ca ngợi/phê phán, khía cạnh được khen hoặc cáo buộc cụ thể.

Văn bản khoa học:
- Dùng thuật ngữ không nhất quán hoặc sai thuật ngữ.
- Biến giả thuyết thành kết luận hoặc tương quan thành nhân quả.
- Bỏ qua điều kiện, phương pháp hoặc hạn chế.
- Gộp kết quả với diễn giải.

Văn bản báo chí:
- Không làm nổi bật sự kiện mới hoặc làm mờ thời gian, địa điểm khi nguồn có nêu.
- Không phân biệt sự kiện với phát ngôn hoặc trộn nhiều sự kiện thành một.
- Chọn chi tiết gây sốc thay cho chi tiết quan trọng.
- Lầm bối cảnh thành tin mới hoặc làm sai sắc thái của nguồn.

Văn bản hành chính:
- Dùng đại từ mơ hồ hoặc không làm rõ chủ thể.
- Làm sai quyền, nghĩa vụ, thủ tục, thời hạn hoặc hiệu lực.
- Dùng thuật ngữ không chính xác/không nhất quán.
- Bỏ mất ngoại lệ hoặc điều kiện quan trọng."""

EXTRACTOR_SYSTEM = "Bạn là chuyên gia phân tích chức năng văn bản tiếng Việt."
ABSTRACTOR_SYSTEM = "Bạn là trợ lý tóm tắt văn bản tiếng Việt trung thành và cô đọng."


def build_extractor_messages(text: str, style_id: int, style: str) -> list[dict]:
    questions = "\n".join(f"{code}. {question}" for code, question in CRITERIA)
    user_prompt = f"""Nhãn phong cách do classifier cung cấp:
- style_id: {style_id}
- style: {style}
- prototype tham khảo: {PROTOTYPES[style]}

Không phân loại lại hoặc thay đổi nhãn. Prototype không phải đáp án bắt buộc.
Hãy đánh giá thực tế đủ 12 tiêu chí dưới đây dựa trên văn bản nguồn:

{questions}

Quy tắc:
1. Trả lời đúng thứ tự I1-I4, P1-P4, T1-T4.
2. answer chỉ là 0 hoặc 1.
3. answer=0 luôn có evidence=[].
4. answer=1 phải có bằng chứng nguyên văn và offset Unicode [start, end).
5. Chỉ trả về một đối tượng JSON, không giải thích thêm.

Văn bản nguồn:
{text}"""
    return [
        {"role": "system", "content": EXTRACTOR_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]


def build_abstractor_messages(
    text: str,
    style: str,
    criteria: list[dict],
    target_len: int,
) -> list[dict]:
    positive_evidence = [
        {
            "criterion_id": row["criterion_id"],
            "question": row["question"],
            "evidence": [span["text"] for span in row["evidence"]],
        }
        for row in criteria
        if row["answer"] == 1
    ]
    user_prompt = f"""Viết một bản tóm tắt tiếng Việt tự nhiên.

Yêu cầu:
- Phong cách đầu ra: {style}.
- Độ dài mục tiêu: khoảng {target_len} từ.
- Ưu tiên thông tin trong bằng chứng chức năng đã được xác nhận.
- Không tự thêm thông tin hoặc slot không có trong nguồn.
- Viết thành một đoạn văn tự nhiên; không dùng nhãn mục, XML hoặc Markdown.
- Trong bảng lỗi bên dưới, chỉ áp dụng phần tương ứng với phong cách yêu cầu.

{SUMMARY_ERROR_GUIDE}

Bằng chứng chức năng:
{json.dumps(positive_evidence, ensure_ascii=False)}

Văn bản nguồn:
{text}"""
    return [
        {"role": "system", "content": ABSTRACTOR_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]


def strip_model_wrappers(text: str) -> str:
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
            raise ValueError("Extractor did not return a JSON object")
        value = json.loads(match.group())
    if not isinstance(value, dict):
        raise ValueError("Extractor output must be one JSON object")
    return value


def validate_criteria(value: dict, source_text: str) -> list[dict]:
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

        checked = []
        for span in evidence:
            span_text = span.get("text")
            start = span.get("start")
            end = span.get("end")
            if not isinstance(span_text, str) or not span_text:
                raise ValueError(f"{code}: evidence text is empty")
            if not isinstance(start, int) or not isinstance(end, int):
                raise ValueError(f"{code}: evidence offsets must be integers")
            if start < 0 or end <= start or end > len(source_text):
                raise ValueError(f"{code}: invalid evidence interval [{start}, {end})")
            if source_text[start:end] != span_text:
                raise ValueError(f"{code}: evidence is not an exact source span")
            checked.append({"text": span_text, "start": start, "end": end})
        output.append(
            {
                "criterion_id": code,
                "question": question,
                "answer": answer,
                "evidence": checked,
            }
        )
    return output


def _require_source(source: str | Path, allow_hub: bool, name: str) -> tuple[str, bool]:
    source = str(source)
    local_path = Path(source).expanduser()
    if local_path.is_dir():
        return str(local_path), True
    if local_path.is_absolute():
        raise FileNotFoundError(f"Local {name} directory not found: {local_path}")
    if allow_hub:
        return source, False
    raise FileNotFoundError(
        f"Local {name} directory not found: {source}. "
        "Provide a local path or explicitly pass --allow-hub."
    )


def _adapter_base(adapter_path: str, explicit_base: str | None) -> str:
    if explicit_base:
        return explicit_base
    config_path = Path(adapter_path) / "adapter_config.json"
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    base = config.get("base_model_name_or_path")
    if not base:
        raise ValueError(
            f"No base_model_name_or_path in {config_path}; provide an explicit base model"
        )
    return str(base)


def _tokenizer_source(
    checkpoint: str,
    base: str | None,
    explicit_tokenizer: str | None,
) -> str:
    if explicit_tokenizer:
        return explicit_tokenizer
    if Path(checkpoint, "tokenizer_config.json").is_file():
        return checkpoint
    return base or checkpoint


def _dtype(device: str):
    if not device.startswith("cuda"):
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_classifier(
    checkpoint: str | Path,
    device: str,
    *,
    base_model: str | None = None,
    tokenizer_path: str | None = None,
    allow_hub: bool = False,
):
    checkpoint, checkpoint_local = _require_source(
        checkpoint, allow_hub, "classifier checkpoint"
    )
    is_adapter = checkpoint_local and Path(checkpoint, "adapter_config.json").is_file()
    base = _adapter_base(checkpoint, base_model) if is_adapter else None
    model_source, model_local = _require_source(
        base or checkpoint, allow_hub, "classifier base model"
    )
    tokenizer_source, tokenizer_local = _require_source(
        _tokenizer_source(checkpoint, base, tokenizer_path),
        allow_hub,
        "classifier tokenizer",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source, local_files_only=tokenizer_local
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        local_files_only=model_local,
        num_labels=4,
        id2label=ID_TO_STYLE,
        label2id=STYLE_TO_ID,
        torch_dtype=_dtype(device),
    )
    if is_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, checkpoint, local_files_only=True
        )
    model.to(device).eval()
    return model, tokenizer


def load_causal_lm(
    checkpoint: str | Path,
    device: str,
    *,
    base_model: str | None = None,
    tokenizer_path: str | None = None,
    allow_hub: bool = False,
    load_in_4bit: bool = False,
):
    checkpoint, checkpoint_local = _require_source(
        checkpoint, allow_hub, "causal-LM checkpoint"
    )
    is_adapter = checkpoint_local and Path(checkpoint, "adapter_config.json").is_file()
    base = _adapter_base(checkpoint, base_model) if is_adapter else None
    model_source, model_local = _require_source(
        base or checkpoint, allow_hub, "causal-LM base model"
    )
    tokenizer_source, tokenizer_local = _require_source(
        _tokenizer_source(checkpoint, base, tokenizer_path),
        allow_hub,
        "causal-LM tokenizer",
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        trust_remote_code=True,
        local_files_only=tokenizer_local,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if load_in_4bit and not device.startswith("cuda"):
        raise ValueError("4-bit inference requires a CUDA device")
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": _dtype(device),
    }
    if load_in_4bit:
        model_kwargs.update(
            quantization_config=_bnb_config(),
            device_map={"": device},
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_source, local_files_only=model_local, **model_kwargs
    )
    if not load_in_4bit:
        model.to(device)
    if is_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, checkpoint, local_files_only=True
        )
    model.eval()
    return model, tokenizer


def _model_device(model) -> torch.device:
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    raise RuntimeError("Could not determine model input device")


def _generate(
    model,
    tokenizer,
    messages: list[dict],
    *,
    max_input_tokens: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(_model_device(model))
    generation_args = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        generation_args.update(temperature=temperature, top_p=top_p)
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generation_args)
    new_ids = output_ids[0, inputs["input_ids"].shape[-1] :]
    return strip_model_wrappers(tokenizer.decode(new_ids, skip_special_tokens=True))


@torch.inference_mode()
def run_classifier(
    text: str,
    model,
    tokenizer,
    *,
    max_length: int = 512,
) -> tuple[int, str, float]:
    device = _model_device(model)
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)
    probabilities = model(**inputs).logits.softmax(dim=-1)[0]
    style_id = int(probabilities.argmax().item())
    if style_id not in ID_TO_STYLE:
        raise ValueError(f"Classifier returned invalid style ID: {style_id}")
    return style_id, ID_TO_STYLE[style_id], float(probabilities[style_id].item())


def run_extractor(
    text: str,
    style_id: int,
    style: str,
    model,
    tokenizer,
    *,
    max_input_tokens: int = 4096,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> list[dict]:
    raw = _generate(
        model,
        tokenizer,
        build_extractor_messages(text, style_id, style),
        max_input_tokens=max_input_tokens,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    return validate_criteria(parse_json_response(raw), text)


def run_abstractor(
    text: str,
    style: str,
    criteria: list[dict],
    target_len: int,
    model,
    tokenizer,
    *,
    max_input_tokens: int = 4096,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> str:
    summary = _generate(
        model,
        tokenizer,
        build_abstractor_messages(text, style, criteria, target_len),
        max_input_tokens=max_input_tokens,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    if not summary:
        raise ValueError("Abstractor returned an empty summary")
    return " ".join(summary.split())


class SummarizationPipeline:
    """Load the three local models once and run them sequentially."""

    def __init__(
        self,
        classifier_path: str | Path = DEFAULT_CLASSIFIER_PATH,
        extractor_path: str | Path = DEFAULT_EXTRACTOR_PATH,
        abstractor_path: str | Path = DEFAULT_ABSTRACTOR_PATH,
        *,
        classifier_base_model: str | None = None,
        extractor_base_model: str | None = None,
        abstractor_base_model: str | None = None,
        classifier_tokenizer: str | None = None,
        extractor_tokenizer: str | None = None,
        abstractor_tokenizer: str | None = None,
        device: str | None = None,
        allow_hub: bool = False,
        load_in_4bit: bool = False,
        classifier_max_length: int = 512,
        max_input_tokens: int = 4096,
        extractor_max_new_tokens: int = 2048,
        abstractor_max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier_max_length = classifier_max_length
        self.max_input_tokens = max_input_tokens
        self.extractor_max_new_tokens = extractor_max_new_tokens
        self.abstractor_max_new_tokens = abstractor_max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        if not 0 <= temperature:
            raise ValueError("temperature must be non-negative")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if not allow_hub:
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"

        print(f"Loading pipeline on {self.device}")
        self.classifier, self.classifier_tokenizer = load_classifier(
            classifier_path,
            self.device,
            base_model=classifier_base_model,
            tokenizer_path=classifier_tokenizer,
            allow_hub=allow_hub,
        )
        self.extractor, self.extractor_tokenizer = load_causal_lm(
            extractor_path,
            self.device,
            base_model=extractor_base_model,
            tokenizer_path=extractor_tokenizer,
            allow_hub=allow_hub,
            load_in_4bit=load_in_4bit,
        )
        self.abstractor, self.abstractor_tokenizer = load_causal_lm(
            abstractor_path,
            self.device,
            base_model=abstractor_base_model,
            tokenizer_path=abstractor_tokenizer,
            allow_hub=allow_hub,
            load_in_4bit=load_in_4bit,
        )

    def __call__(
        self,
        text: str,
        *,
        target_len: int = 80,
        verbose: bool = False,
    ) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if not isinstance(target_len, int) or target_len < 1:
            raise ValueError("target_len must be a positive integer")

        style_id, style, confidence = run_classifier(
            text,
            self.classifier,
            self.classifier_tokenizer,
            max_length=self.classifier_max_length,
        )
        if verbose:
            print(f"style={style} id={style_id} confidence={confidence:.4f}")

        criteria = run_extractor(
            text,
            style_id,
            style,
            self.extractor,
            self.extractor_tokenizer,
            max_input_tokens=self.max_input_tokens,
            max_new_tokens=self.extractor_max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        if verbose:
            active = [row["criterion_id"] for row in criteria if row["answer"] == 1]
            print(f"active_criteria={active}")

        summary = run_abstractor(
            text,
            style,
            criteria,
            target_len,
            self.abstractor,
            self.abstractor_tokenizer,
            max_input_tokens=self.max_input_tokens,
            max_new_tokens=self.abstractor_max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        if verbose:
            print(f"summary={summary}")

        return {
            "text": text,
            "predicted_style_id": style_id,
            "predicted_style": style,
            "style_confidence": confidence,
            "predicted_criteria": criteria,
            "target_len": target_len,
            "predicted_summary": summary,
            "observed_len": len(summary.split()),
        }


def read_input(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record.get("text"), str) or not record["text"].strip():
                raise ValueError(f"{path}:{line_number} is missing non-empty 'text'")
            records.append(record)
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text")
    inputs.add_argument("--input-file", type=Path, help="JSONL containing a text field")
    parser.add_argument("--output-file", type=Path)
    parser.add_argument("--target-len", type=int, default=80)

    parser.add_argument("--classifier-path", default=str(DEFAULT_CLASSIFIER_PATH))
    parser.add_argument("--extractor-path", default=str(DEFAULT_EXTRACTOR_PATH))
    parser.add_argument("--abstractor-path", default=str(DEFAULT_ABSTRACTOR_PATH))
    parser.add_argument("--classifier-base-model")
    parser.add_argument("--extractor-base-model")
    parser.add_argument("--abstractor-base-model")
    parser.add_argument("--classifier-tokenizer")
    parser.add_argument("--extractor-tokenizer")
    parser.add_argument("--abstractor-tokenizer")
    parser.add_argument("--allow-hub", action="store_true")

    parser.add_argument("--device", help="cpu, cuda, or cuda:N")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--classifier-max-length", type=int, default=512)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--extractor-max-new-tokens", type=int, default=2048)
    parser.add_argument("--abstractor-max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = SummarizationPipeline(
        classifier_path=args.classifier_path,
        extractor_path=args.extractor_path,
        abstractor_path=args.abstractor_path,
        classifier_base_model=args.classifier_base_model,
        extractor_base_model=args.extractor_base_model,
        abstractor_base_model=args.abstractor_base_model,
        classifier_tokenizer=args.classifier_tokenizer,
        extractor_tokenizer=args.extractor_tokenizer,
        abstractor_tokenizer=args.abstractor_tokenizer,
        device=args.device,
        allow_hub=args.allow_hub,
        load_in_4bit=args.load_in_4bit,
        classifier_max_length=args.classifier_max_length,
        max_input_tokens=args.max_input_tokens,
        extractor_max_new_tokens=args.extractor_max_new_tokens,
        abstractor_max_new_tokens=args.abstractor_max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    input_records = (
        [{"text": args.text, "target_len": args.target_len}]
        if args.text is not None
        else read_input(args.input_file)
    )

    outputs = []
    for index, record in enumerate(input_records, 1):
        if not args.quiet:
            print(f"[{index}/{len(input_records)}]")
        target_len = record.get("target_len", args.target_len)
        result = pipeline(record["text"], target_len=target_len, verbose=not args.quiet)
        outputs.append({**record, **result})

    if args.output_file:
        write_jsonl(args.output_file, outputs)
        print(f"Saved {len(outputs)} records to {args.output_file}")
    else:
        for output in outputs:
            print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
