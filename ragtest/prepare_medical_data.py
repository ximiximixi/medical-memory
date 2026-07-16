"""Convert the medical JSON-lines dataset into GraphRAG documents."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


FIELD_LABELS = (
    ("desc", "简介"),
    ("category", "分类"),
    ("cause", "病因"),
    ("prevent", "预防"),
    ("symptom", "症状"),
    ("check", "检查"),
    ("acompany", "并发疾病"),
    ("easy_get", "易感人群"),
    ("get_prob", "患病概率"),
    ("get_way", "传播方式"),
    ("cure_department", "就诊科室"),
    ("cure_way", "治疗方式"),
    ("cure_lasttime", "治疗周期"),
    ("cured_prob", "治愈率"),
    ("cost_money", "治疗费用"),
    ("yibao_status", "医保情况"),
    ("recommand_drug", "推荐药物"),
    ("common_drug", "常用药物"),
    ("drug_detail", "药物详情"),
    ("recommand_eat", "推荐食物"),
    ("do_eat", "宜吃食物"),
    ("not_eat", "忌吃食物"),
)


def value_to_text(value: Any) -> str:
    """Convert a source value into readable text without losing information."""
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, dict):
        parts = [value_to_text(item) for item in value.values()]
        return "；".join(part for part in parts if part)
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        parts = [value_to_text(item) for item in value]
        return "；".join(part for part in parts if part)
    return str(value)


def document_id(record: dict[str, Any], raw_line: str) -> str:
    """Use the Mongo object id when available, otherwise derive a stable id."""
    source_id = record.get("_id")
    if isinstance(source_id, dict) and source_id.get("$oid"):
        return str(source_id["$oid"])
    if source_id:
        return str(source_id)
    return hashlib.sha256(raw_line.encode("utf-8")).hexdigest()


def convert_record(record: dict[str, Any], raw_line: str) -> dict[str, str]:
    """Create one GraphRAG document from a medical record."""
    title = value_to_text(record.get("name")) or "未命名疾病"
    sections = [f"疾病名称：{title}"]
    for field, label in FIELD_LABELS:
        value = value_to_text(record.get(field))
        if value:
            sections.append(f"{label}：{value}")
    return {
        "id": document_id(record, raw_line),
        "title": title,
        "text": "\n".join(sections),
    }


def convert(source: Path, output: Path, pilot_output: Path, pilot_size: int) -> None:
    """Stream-convert the source file and write full and pilot datasets."""
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    ids: set[str] = set()
    text_characters = 0
    with (
        source.open(encoding="utf-8") as source_file,
        output.open("w", encoding="utf-8") as output_file,
        pilot_output.open("w", encoding="utf-8") as pilot_file,
    ):
        for line_number, raw_line in enumerate(source_file, start=1):
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            if not isinstance(record, dict):
                raise TypeError(f"Line {line_number} is not a JSON object")
            document = convert_record(record, raw_line)
            if document["id"] in ids:
                raise ValueError(f"Duplicate document id at line {line_number}")
            ids.add(document["id"])
            encoded = json.dumps(document, ensure_ascii=False, separators=(",", ":"))
            output_file.write(encoded + "\n")
            if count < pilot_size:
                pilot_file.write(encoded + "\n")
            count += 1
            text_characters += len(document["text"])

    print(
        json.dumps(
            {
                "documents": count,
                "unique_ids": len(ids),
                "text_characters": text_characters,
                "pilot_documents": min(count, pilot_size),
                "output": str(output),
                "pilot_output": str(pilot_output),
            },
            ensure_ascii=False,
        )
    )


def main() -> None:
    """Parse arguments and convert the dataset."""
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot-output", type=Path, required=True)
    parser.add_argument("--pilot-size", type=int, default=50)
    args = parser.parse_args()
    convert(args.source, args.output, args.pilot_output, args.pilot_size)


if __name__ == "__main__":
    main()
