from backend.llm_parser import parse_instruction_with_gpt4o_mini

def _ensure_rules(rules_or_instruction):
    if isinstance(rules_or_instruction, str):
        return parse_instruction_with_gpt4o_mini(rules_or_instruction) or {}
    return rules_or_instruction or {}

def filter_by_rules(results, rules_or_instruction, image_width):
    rules = _ensure_rules(rules_or_instruction)

    filtered = []
    for r in results:
        ok = True

        # Glasses
        need_glasses = rules.get("need_glasses")
        if need_glasses is not None:
            if r.get("has_glasses") != need_glasses:
                ok = False

        # Location
        prefer_position = rules.get("prefer_position")
        if prefer_position is not None:
            cx = (r["box"][0] + r["box"][2]) / 2 / image_width
            if prefer_position == "left" and cx > 0.33:
                ok = False
            if prefer_position == "center" and not (0.33 <= cx <= 0.66):
                ok = False
            if prefer_position == "right" and cx < 0.66:
                ok = False
                
        # expression if we have the model
        expression = rules.get("expression")
        if expression is not None:
            if r.get("expression") != expression:
                ok = False

        # age if we have the model
        age = rules.get("age")
        if age is not None:
            if r.get("age") != age:
                ok = False

        if ok:
            filtered.append(r)

    return filtered
