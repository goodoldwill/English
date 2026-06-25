#!/usr/bin/env python3
"""
Contract extraction engine.
Usage: python extract.py <contract_file>

Extracts three attributes from a contract using Claude:
  - Total contract value
  - Signature date (executed date, not just effective date)
  - Termination for convenience (clause + notice period)

Each attribute returns: value, proof_clause, confidence (0-1).
Returns "cannot determine" when an attribute cannot be found.
"""

import sys
import os
import json
import textwrap
import anthropic

ATTRIBUTES = [
    {
        "name": "total_contract_value",
        "label": "Total Contract Value",
        "prompt": """Extract the TOTAL CONTRACT VALUE from this contract.

The total contract value is the maximum, guaranteed, or stated total dollar amount
the contracting parties have agreed to. Look for:
- An explicit "total value", "contract value", "maximum value", or "not to exceed" amount
- A fixed fee, retainer, or lump sum that represents the whole deal
- If fees are itemized in schedules or exhibits, look for a total or aggregate figure

Do NOT return individual line items, hourly rates, or per-unit prices unless that
is the only financial term stated. If the contract references schedules for pricing
but states no aggregate total, note that.

If the contract has redacted amounts (e.g. "[***]"), report "cannot determine" —
do not guess.

Return ONLY valid JSON in this exact shape:
{
  "value": "<the total value as stated in the contract, or 'cannot determine'>",
  "proof_clause": "<exact verbatim text from the contract that supports this value, or empty string if cannot determine>",
  "confidence": <float 0.0 to 1.0>,
  "reasoning": "<one sentence explaining your confidence level>"
}""",
    },
    {
        "name": "signature_date",
        "label": "Signature Date",
        "prompt": """Extract the SIGNATURE DATE (execution date) from this contract.

The signature date is the date the parties actually signed/executed the agreement —
not the "Effective Date" recited in the preamble, and not a date mentioned in
recitals or schedules.

Priority order:
1. Dates appearing in the signature block (e.g. "Signed this ___ day of ___")
2. "As of" or "executed on" dates in the signature block
3. If the signature block has a blank ("____") or no date, check for a notary date
   or acknowledgement date
4. Only fall back to the preamble Effective Date if there is literally no date
   anywhere in a signature block — and note this clearly in reasoning

If multiple parties signed on different dates, return the later date (the date
the agreement was fully executed) and note both dates in the proof clause.

Return ONLY valid JSON in this exact shape:
{
  "value": "<the signature/execution date, or 'cannot determine'>",
  "proof_clause": "<exact verbatim text from the contract signature block or date reference>",
  "confidence": <float 0.0 to 1.0>,
  "reasoning": "<one sentence explaining your confidence level and what type of date this is>"
}""",
    },
    {
        "name": "termination_for_convenience",
        "label": "Termination for Convenience",
        "prompt": """Determine whether this contract contains a TERMINATION FOR CONVENIENCE clause.

A termination for convenience clause (also called "termination at will" or
"termination without cause") allows one or both parties to end the agreement
WITHOUT needing to cite a breach or default by the other party. This is distinct
from termination for cause/breach.

Extract:
1. Whether such a clause exists (yes/no)
2. Which party holds the right (client, contractor, or both)
3. What notice period is required (e.g. "30 days written notice")
4. The exact clause text

If the contract only allows termination for cause/breach, return "No termination
for convenience clause found" as the value.

If there is a convenience termination right but no notice period stated, note that.

Return ONLY valid JSON in this exact shape:
{
  "value": "<summary: e.g. 'Either party may terminate with 30 days written notice' or 'No termination for convenience clause found'>",
  "proof_clause": "<exact verbatim text of the termination for convenience clause, or empty string if not found>",
  "confidence": <float 0.0 to 1.0>,
  "reasoning": "<one sentence explaining your confidence level>"
}""",
    },
]


def load_contract(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    # Truncate very long contracts to ~100k chars to stay within context
    if len(text) > 120_000:
        text = text[:120_000] + "\n\n[... contract truncated for length ...]"
    return text


def extract_attribute(client: anthropic.Anthropic, contract_text: str, attr: dict) -> dict:
    system = (
        "You are a contract analysis expert. You extract specific attributes from legal contracts "
        "with precision. You always cite exact verbatim text from the contract. You never fabricate "
        "values. When unsure, you assign a lower confidence score. You return only valid JSON."
    )

    user = f"""CONTRACT TEXT:
---
{contract_text}
---

TASK:
{attr['prompt']}"""

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": user}],
    )

    raw = message.content[0].text.strip()

    # Strip markdown code fences if present
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    return json.loads(raw)


def print_result(label: str, result: dict) -> None:
    width = 80
    bar = "─" * width

    print(f"\n{'═' * width}")
    print(f"  {label}")
    print(f"{'═' * width}")

    value = result.get("value", "cannot determine")
    confidence = result.get("confidence", 0.0)
    reasoning = result.get("reasoning", "")
    proof = result.get("proof_clause", "")

    conf_pct = int(confidence * 100)
    conf_bar_len = int(confidence * 20)
    conf_bar = "█" * conf_bar_len + "░" * (20 - conf_bar_len)

    print(f"\nVALUE:      {value}")
    print(f"CONFIDENCE: [{conf_bar}] {conf_pct}%")
    if reasoning:
        print(f"REASONING:  {reasoning}")

    if proof:
        print(f"\nPROOF CLAUSE:")
        wrapped = textwrap.fill(proof, width=width - 4, initial_indent="    ", subsequent_indent="    ")
        print(wrapped)
    else:
        print(f"\nPROOF CLAUSE: (none found)")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python extract.py <contract_file>")
        sys.exit(1)

    contract_path = sys.argv[1]
    if not os.path.exists(contract_path):
        print(f"Error: file not found: {contract_path}")
        sys.exit(1)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable not set.")
        sys.exit(1)

    print(f"Loading contract: {contract_path}")
    contract_text = load_contract(contract_path)
    print(f"Contract length: {len(contract_text):,} characters\n")

    client = anthropic.Anthropic(api_key=api_key)

    results = {}
    for attr in ATTRIBUTES:
        print(f"Extracting: {attr['label']}...", end=" ", flush=True)
        try:
            result = extract_attribute(client, contract_text, attr)
            results[attr["name"]] = result
            print("done")
        except json.JSONDecodeError as e:
            print(f"JSON parse error: {e}")
            results[attr["name"]] = {
                "value": "cannot determine",
                "proof_clause": "",
                "confidence": 0.0,
                "reasoning": f"Extraction failed: {e}",
            }
        except Exception as e:
            print(f"error: {e}")
            results[attr["name"]] = {
                "value": "cannot determine",
                "proof_clause": "",
                "confidence": 0.0,
                "reasoning": f"Extraction failed: {e}",
            }

    print(f"\n{'═' * 80}")
    print(f"  EXTRACTION RESULTS — {os.path.basename(contract_path)}")

    for attr in ATTRIBUTES:
        print_result(attr["label"], results[attr["name"]])

    print(f"\n{'═' * 80}\n")


if __name__ == "__main__":
    main()
