def parser_text_instruction(text:str):
    """
    Args:
        text: natural instructions
    outputs:
        {
            "need_glasses": True / False / None
        }
    """

    text = text.lower()

    if "glasses" in text:
        return {"need_glasses": True}
    
    if "not wearing glasses" in text:
        return {"need_glasses": False}
    
    return {"need_glasses": None}
