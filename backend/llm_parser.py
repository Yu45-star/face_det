from openai import OpenAI
import json
import re
import os

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY is not set. Please export it before running.")

client = OpenAI(api_key=api_key)

SYSTEM_PROMPT = """
You are a visual filter rule generator.
Users will provide you with a natural language instruction.
You must convert it into a JSON rule.
Return only JSON; do not provide explanations.
Available fields are as follows (return null if the instruction does not involve a field):
{
  "need_glasses": true/false/null,        # Wear glasses/Don't wear glasses/Don't care
  "prefer_position": "left/right/center/null",
  "expression": "angry/happy/neutral/null",
  "age": "young/old/null"
}
"""

def safe_parse_json(text: str):
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        text = m.group(0)
    return json.loads(text)

def parse_instruction_with_gpt4o_mini(instruction: str):
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction}
        ],
        temperature=0
    )
    text = resp.choices[0].message.content.strip()
    try:
        rules = safe_parse_json(text)
    except Exception as e:
        print("⚠️ JSON parse failed:", e)
        print("Raw LLM output:", text)
        rules = None
    return rules
