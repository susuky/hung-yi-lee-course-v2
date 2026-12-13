"""HW3 interactive follow-along, using one local Qwen model and Gradio 6.0.2."""
from pathlib import Path
import sys, importlib.util, json, copy
ROOT=Path(__file__).resolve().parents[1]
# The project's isolated Gradio install follows the main environment in sys.path.
sys.path.append(str(ROOT/".qa/genai2024-hw3-ui-site"))
import gradio as gr
spec=importlib.util.spec_from_file_location("hw3_mechanics",ROOT/"experiments/genai2024-hw3-mechanics.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
EXPORTDIR=ROOT/"experiments/genai2024-hw3/ui-exports"

def visible_messages(history):
    result=[]
    for user,answer in history:
        result.extend([{"role":"user","content":user},{"role":"assistant","content":answer}])
    return result

def build_app(backend=None):
    cfg=dict(m.DEFAULT)
    engine=backend if backend is not None else m.LocalBackend(cfg)
    def namespace(branch,task,prompt):
        c=dict(cfg);c["role_prompt"]=prompt
        return m.official_functions(branch,task,engine,c)
    def last_request():
        if not engine.calls:
            return {}
        call=engine.calls[-1]
        out={"原函式格式":call["original_format"],
             "原函式送出的內容":call["original_payload"]}
        if "input_tokens" in call:
            out.update({"Qwen輸入token":call["input_tokens"],
                        "新增token":call["output_tokens_including_eos"],
                        "最後是EOS":call["ended_with_eos"]})
        return out
    def prepare(task,branch):
        if task=="summary":
            return cfg["summary_prompt"],cfg["article"],[],[],{},gr.update(value="",visible=False)
        if task=="custom":
            return cfg["custom_prompt"],cfg["custom_inputs"][0],[],[],{},gr.update(value=cfg["description"],label="任務描述",visible=True)
        prompt=cfg["role_prompt"]
        ns=namespace(branch,"role",prompt)
        history=ns["interact_roleplay"]([],prompt)
        return prompt,cfg["role_inputs"][0],visible_messages(history),history,last_request(),gr.update(value=cfg["character"],label="角色描述",visible=True)
    def send(branch,task,prompt,user,history):
        ns=namespace(branch,task,prompt)
        pairs=copy.deepcopy(history)
        if task=="summary":
            pairs=ns["interact_summarization"](prompt,user,cfg["temperature"])
        elif task=="role":
            pairs=ns["interact_roleplay"](pairs,user,cfg["temperature"])
        else:
            pairs=ns["interact_customize"](pairs,prompt,user,cfg["temperature"])
        return visible_messages(pairs),pairs,last_request()
    def reset(branch,task,prompt):
        before=len(engine.calls)
        pairs=namespace(branch,task,prompt)["reset"]()
        trace=last_request() if len(engine.calls)>before else {"重設":"原函式回傳空清單；沒有呼叫模型。"}
        return visible_messages(pairs),pairs,trace
    def export(branch,task,prompt,user,history,description):
        ns=namespace(branch,task,prompt)
        folder=EXPORTDIR/branch/task
        with m.working_directory(folder):
            if task=="summary":
                ns["export_summarization"](history,user);filename="part1.json"
            elif task=="role":
                ns["export_roleplay"](history,description);filename="part2.json"
            else:
                ns["export_customized"](history,description);filename="part3.json"
        return str(folder/filename)

    with gr.Blocks(title="2024 HW3：把聊天函式接成應用") as demo:
        gr.Markdown("# 把聊天函式接成應用")
        gr.Markdown("Qwen2.5-0.5B-Instruct · CPU · greedy")
        with gr.Row():
            branch=gr.Radio([("Gemini 原函式","gemini"),("OpenAI 原函式","openai")],
                            value="openai",label="課堂程式")
            task=gr.Dropdown([("摘要","summary"),("角色扮演","role"),("反義詞","custom")],
                             value="summary",label="任務",allow_custom_value=False)
        description=gr.Textbox(value="",label="任務描述",visible=False)
        prompt=gr.Textbox(value=cfg["summary_prompt"],label="提示",lines=3)
        user=gr.Textbox(value=cfg["article"],label="輸入",lines=5)
        with gr.Row():
            send_button=gr.Button("送出",variant="primary")
            reset_button=gr.Button("重設")
            export_button=gr.Button("匯出 JSON")
        chat=gr.Chatbot(label="對話",height=330)
        state=gr.State([])
        download=gr.File(label="JSON 檔案",interactive=False)
        with gr.Accordion("這次送出的訊息",open=False):
            trace=gr.JSON(label="請求")
        common=[branch,task,prompt,user,state]
        send_button.click(send,inputs=common,outputs=[chat,state,trace],api_name="send")
        reset_button.click(reset,inputs=[branch,task,prompt],outputs=[chat,state,trace],api_name="reset")
        export_button.click(export,inputs=[*common,description],outputs=[download],api_name="export")
        task.change(prepare,inputs=[task,branch],outputs=[prompt,user,chat,state,trace,description],api_name="prepare_task")
        branch.change(prepare,inputs=[task,branch],outputs=[prompt,user,chat,state,trace,description],api_name="prepare_branch")
    demo.queue(default_concurrency_limit=1)
    return demo

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=7863)
    args=p.parse_args()
    build_app().launch(server_name="127.0.0.1",server_port=args.port,
                       share=False,allowed_paths=[str(EXPORTDIR)])
