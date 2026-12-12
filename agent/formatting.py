"""Problem-derived answer contracts and strict final-answer normalization."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_TEMPLATE_ITEM = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*=\s*<\s*(?:integer|int|number)\s*>?", re.I)


def ascii_digits(text: str) -> str:
    return str(text or "").translate(_DIGITS).replace("٫", ".").replace("٬", ",")


@dataclass
class AnswerSpec:
    kind: str = "text"  # template, options, letter, integer, digits, text
    labels: list[str] = field(default_factory=list)
    options: list[str] = field(default_factory=list)
    width: int = 0
    template: str = ""

    def describe(self) -> str:
        if self.kind == "template":
            return "exactly: " + ", ".join(f"{x}=<integer>" for x in self.labels)
        if self.kind == "options":
            return "exactly one of: " + " | ".join(self.options)
        if self.kind == "letter":
            return "one Latin letter only"
        if self.kind == "integer":
            return "one integer only, with no units or explanation"
        if self.kind == "digits":
            return f"a {self.width}-digit code only"
        return "only the requested final value; no explanation"


def extract_spec(problem: str) -> AnswerSpec:
    text = ascii_digits(problem).replace("\r", "")
    labels = []
    for line in text.splitlines():
        found = _TEMPLATE_ITEM.findall(line)
        if len(found) >= 2:
            labels = found
            break
    if labels:
        return AnswerSpec(kind="template", labels=labels)

    # The answer choices must form a short block of plain Latin lines near the end.
    lines = [line.strip().lstrip("-•* ").strip() for line in text.splitlines()]
    cue = re.compile(r"یکی از|گزینه|عبارت|دقیقاً یکی|exactly one|one of the following|following options", re.I)
    cue_positions = [i for i, line in enumerate(lines) if cue.search(line)]
    if cue_positions:
        start = cue_positions[-1]
        block = []
        for line in lines[start + 1:]:
            if not line:
                if block:
                    continue
                continue
            if len(line) <= 100 and re.fullmatch(r"[A-Za-z0-9_=, .-]+", line):
                block.append(line)
            elif block:
                break
        if len(block) >= 2:
            return AnswerSpec(kind="options", options=block)

    # A final block of standalone options may follow the instruction line.
    for i in range(len(lines) - 1, -1, -1):
        block = []
        j = i
        while j >= 0 and lines[j] and len(lines[j]) <= 100 and re.fullmatch(r"[A-Za-z0-9_=, .-]+", lines[j]):
            block.insert(0, lines[j]); j -= 1
        if len(block) >= 2 and any(cue.search(x) for x in lines[max(0, j - 2):j + 1]):
            return AnswerSpec(kind="options", options=block)

    flat = text.lower()
    m = re.search(r"(\d+)\s*[- ]?\s*(?:رقمی|digit)", flat)
    if m and ("کد" in flat or "code" in flat or "رقم" in flat):
        return AnswerSpec(kind="digits", width=int(m.group(1)))
    word_widths = {"دو": 2, "سه": 3, "چهار": 4, "پنج": 5, "شش": 6, "هفت": 7}
    for word, width in word_widths.items():
        if re.search(rf"{word}\s*[-‌ ]?\s*رقمی", flat) and ("کد" in flat or "رقم" in flat):
            return AnswerSpec(kind="digits", width=width)
    if re.search(r"فقط\s*حرف|فقط\s*حرف\s*آن|only\s+the\s+letter|single\s+letter", flat):
        return AnswerSpec(kind="letter")
    if re.search(r"عدد\s*صحیح|integer|only\s+the\s+integer|فقط\s*عدد|یکی\s*از\s*اعداد|one\s+of\s+the\s+numbers", flat):
        return AnswerSpec(kind="integer")
    return AnswerSpec()


def clean_text(raw: str) -> str:
    s = ascii_digits(raw).strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S | re.I)
    s = re.sub(r"^\s*```[\w-]*\s*|\s*```\s*$", "", s, flags=re.S)
    # Prefer the last explicitly tagged answer line.
    matches = re.findall(r"(?im)^\s*(?:final\s*answer|answer|پاسخ\s*نهایی|پاسخ|جواب)\s*[:：=]\s*(.*?)\s*$", s)
    if matches:
        s = matches[-1]
    else:
        s = next((line.strip() for line in reversed(s.splitlines()) if line.strip()), "")
    s = s.strip().strip("`'\"“”‘’«»* ")
    s = re.sub(r"[.!؛;]+$", "", s).strip()
    return s


def normalize_answer(raw: str, spec: AnswerSpec) -> str | None:
    s = clean_text(str(raw or ""))
    if not s:
        return None
    if spec.kind == "template":
        values = []
        for label in spec.labels:
            m = re.search(rf"(?i)(?:^|[,;\s]){re.escape(label)}\s*=\s*(-?\d+)", s)
            if not m:
                values = []
                break
            values.append(m.group(1))
        if not values:
            nums = re.findall(r"-?\d+", s)
            if len(nums) == len(spec.labels):
                values = nums
        if len(values) != len(spec.labels):
            return None
        return ", ".join(f"{label}={value}" for label, value in zip(spec.labels, values))
    if spec.kind == "options":
        key = re.sub(r"\s+", "", s).casefold()
        for option in spec.options:
            if re.sub(r"\s+", "", option).casefold() == key:
                return option
        # Accept a choice quoted in a sentence only if it matches exactly one option.
        hits = [o for o in spec.options if re.sub(r"\s+", "", o).casefold() in key]
        return hits[0] if len(hits) == 1 else None
    if spec.kind == "letter":
        m = re.search(r"\b([A-Za-z])\b", s)
        return m.group(1).upper() if m else None
    if spec.kind == "integer":
        m = re.fullmatch(r"[-+]?\d+", s)
        if m:
            return str(int(s))
        nums = re.findall(r"[-+]?\d+", s)
        return str(int(nums[-1])) if nums else None
    if spec.kind == "digits":
        matches = re.findall(rf"(?<!\d)\d{{{spec.width}}}(?!\d)", s)
        return matches[-1] if matches else None
    return s if len(s) <= 240 else None
