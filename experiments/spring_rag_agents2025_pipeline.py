# -*- coding: utf-8 -*-
"""Paste after the official HW1 model, search() and LLMAgent cells."""
PAGE_TOKEN_LIMIT = 3000

question_extraction_agent = LLMAgent(
    role_description="你負責整理問題。",
    task_description=(
        "保留真正需要回答的問句。人物、年份、課程、編號和所問關係都要留下。"
        "只輸出核心問句。"))
keyword_extraction_agent = LLMAgent(
    role_description="你負責準備網頁搜尋詞。",
    task_description=(
        "找出人物、主題和所問關係，保留會影響答案的年份與編號。"
        "輸出一行精簡搜尋詞。"))
qa_agent = LLMAgent(
    role_description="你根據提供的網頁文字回答問題，使用繁體中文。",
    task_description=(
        "依核心問題尋找對應資料，只輸出所問的人名、數字或短語。"
        "找不到資料支持的答案時，輸出「資料不足」。"))

def clip_page(text):
    ids = llama3.tokenize(text.encode("utf-8"), add_bos=False)
    return llama3.detokenize(ids[:PAGE_TOKEN_LIMIT]).decode("utf-8", errors="ignore")

def answer_message(core_question, pages):
    context = "\n\n".join(
        f"資料 {i}\n{clip_page(page)}"
        for i, page in enumerate(pages, 1))
    return f"核心問題：{core_question}\n\n資料：\n{context}"

async def pipeline_medium(question: str) -> str:
    pages = await search(question, n_results=3)
    return qa_agent.inference(answer_message(question, pages)).strip()

async def pipeline(question: str) -> str:
    core = question_extraction_agent.inference(question).strip()
    keywords = keyword_extraction_agent.inference(question).strip()
    pages = await search(keywords, n_results=3)
    return qa_agent.inference(answer_message(core, pages)).strip()
