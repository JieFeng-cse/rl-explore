"""
Extract and archive all explicit user prompts from the Antigravity conversation transcript
into `/data/jiefeng/agent-exploration/rl/user_prompts/` (`ALL_USER_PROMPTS.md`, `user_prompts.json`,
and `user_prompts.jsonl`).

Follows compact-first transcript reading: scans `transcript.jsonl` first and only seeks to the
matching line in `transcript_full.jsonl` if `truncated_fields` is present on a user-input entry.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List

CONV_ID = "f5dfc86f-78b7-41e9-8f9b-77d419602335"
LOG_DIR = Path(f"/home/jiefeng/.gemini/antigravity-cli/brain/{CONV_ID}/.system_generated/logs")
OUT_DIR = Path("/data/jiefeng/agent-exploration/rl/user_prompts")

USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)


def extract_prompt_text(raw_content: str) -> str:
    m = USER_REQ_RE.search(raw_content)
    if m:
        return m.group(1).strip()
    if "<SYSTEM_MESSAGE>" in raw_content and "<USER_REQUEST>" not in raw_content:
        return ""
    return raw_content.strip()


def read_specific_full_lines(full_path: Path, target_line_nums: set[int]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    if not target_line_nums or not full_path.exists():
        return out
    max_ln = max(target_line_nums)
    with full_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx in target_line_nums:
                out[idx] = json.loads(line)
            if idx >= max_ln:
                break
    return out


def export_prompts() -> List[Dict[str, Any]]:
    compact_path = LOG_DIR / "transcript.jsonl"
    full_path = LOG_DIR / "transcript_full.jsonl"
    assert compact_path.exists(), f"Missing transcript: {compact_path}"

    candidates: List[tuple[int, Dict[str, Any]]] = []
    need_full: set[int] = set()

    with compact_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("source") == "USER_EXPLICIT" or d.get("type") == "USER_INPUT":
                candidates.append((line_idx, d))
                if d.get("truncated_fields"):
                    need_full.add(line_idx)

    full_lookup = read_specific_full_lines(full_path, need_full)

    prompts: List[Dict[str, Any]] = []
    for line_idx, d in candidates:
        rec = full_lookup.get(line_idx, d)
        raw = str(rec.get("content", ""))
        text = extract_prompt_text(raw)
        if not text:
            continue
        prompts.append(
            {
                "prompt_number": len(prompts) + 1,
                "step_index": rec.get("step_index"),
                "created_at": rec.get("created_at"),
                "prompt": text,
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "user_prompts.json").write_text(json.dumps(prompts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (OUT_DIR / "user_prompts.jsonl").open("w", encoding="utf-8") as jf:
        for p in prompts:
            jf.write(json.dumps(p, ensure_ascii=False) + "\n")

    md_lines = [
        "# All User Prompts — RL Exploration & PMCC Evolution",
        "",
        f"- **Conversation ID:** `{CONV_ID}`",
        f"- **Total Explicit User Prompts:** `{len(prompts)}`",
        "",
        "---",
        "",
    ]
    for p in prompts:
        ts = p["created_at"] or "unknown-time"
        md_lines.append(f"### Prompt #{p['prompt_number']} (`{ts}`, step `{p['step_index']}`)")
        md_lines.append("")
        md_lines.append(p["prompt"])
        md_lines.append("")

    (OUT_DIR / "ALL_USER_PROMPTS.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Exported {len(prompts)} explicit user prompts to {OUT_DIR}", flush=True)
    return prompts


if __name__ == "__main__":
    pts = export_prompts()
    for p in pts[-5:]:
        print(f"  #{p['prompt_number']} [{p['created_at']}]: {p['prompt'][:90]}")
