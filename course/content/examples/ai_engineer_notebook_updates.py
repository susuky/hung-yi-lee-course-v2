"""ML2026 HW2 illustrated-lesson companion: connect the official notebook.

In Colab, run the official cells through Config/config first. Upload this file
and ai_engineer_feedback.py to /content. Replace the original main cell with:

    %run -i /content/ai_engineer_notebook_updates.py
    journal = main()

The -i option uses the notebook's existing Agent, Node, Journal, Interpreter,
cfg, and wrap_code. This file replaces the three prompts, result evaluation,
save_run, and main; Interpreter and Config stay as supplied in the notebook.
"""

import json
from pathlib import Path

from ai_engineer_feedback import (
    apply_validation_feedback,
    clear_previous_outputs,
    read_index,
)


SOLUTION_REQUIREMENTS = """
Generate one complete Python script for this ten-class image task.
Read train.json, val.json, and test.json from the given data directory.
Images are under train/, val/, and test/ respectively; join split and filename.
Build one label-to-index mapping from train labels; reuse its inverse at output.
Use a CNN such as ResNet18 and train for five epochs for this first experiment.
Update weights on train only. Keep validation and test preprocessing fixed.
Use validation images to produce predictions; use validation labels to score
and choose the epoch. Reload that epoch's weights before both final outputs.
Write /content/val_pred.json and /content/pred.json as JSON lists.
Each item contains the original integer id and a string pred with an idol name.
Cover all validation or test IDs exactly once in the corresponding output.
Use only the provided task data. Test metadata has no label field.
Set Python, NumPy, and PyTorch seeds to 531 inside the generated script.
Print epoch, training loss, and validation correct/total and accuracy.
Put the work inside train_and_predict(), then call train_and_predict() directly
at top level at the end, so the notebook's exec worker starts the training.
Explain the plan briefly, then return one Python code block with all imports.
""".strip()


def _draft(self):
    user_message = "\n\n".join([
        f"Task: {self.cfg.task_goal}",
        f"Data directory: {self.cfg.data_dir}",
        str(self.data_preview),
        SOLUTION_REQUIREMENTS,
    ])
    plan, code = self.plan_and_code_query(
        system_message="You are an AI engineer implementing an image classifier.",
        user_message=user_message,
    )
    return Node(plan=plan, code=code)


def _debug(self, parent_node):
    user_message = "\n\n".join([
        f"Task: {self.cfg.task_goal}",
        f"Data directory: {self.cfg.data_dir}",
        f"Previous code:\n{wrap_code(parent_node.code)}",
        f"Execution output:\n{parent_node.term_out}",
        f"Evaluator feedback:\n{parent_node.analysis}",
        str(self.data_preview),
        "Identify the cause of this failure and return the corrected full script.",
        SOLUTION_REQUIREMENTS,
    ])
    plan, code = self.plan_and_code_query(
        system_message="You are an AI engineer debugging an image classifier.",
        user_message=user_message,
    )
    return Node(plan=plan, code=code, parent=parent_node)


def _improve(self, parent_node):
    user_message = "\n\n".join([
        f"Task: {self.cfg.task_goal}",
        f"Data directory: {self.cfg.data_dir}",
        f"Experiment memory:\n{self.journal.generate_summary()}",
        f"Parent validation accuracy: {parent_node.metric}",
        f"Parent code:\n{wrap_code(parent_node.code)}",
        "Choose one change, explain why it may help, and return the full script.",
        SOLUTION_REQUIREMENTS,
    ])
    plan, code = self.plan_and_code_query(
        system_message="You are an AI engineer improving an image classifier.",
        user_message=user_message,
    )
    return Node(plan=plan, code=code, parent=parent_node)


def parse_exec_result(self, node, exec_result):
    root = Path(self.cfg.data_dir)
    train_rows = json.loads((root / "train.json").read_text(encoding="utf-8"))
    class_names = {row["label"] for row in train_rows}
    apply_validation_feedback(
        node, exec_result, root / "val.json",
        "/content/val_pred.json", class_names,
    )
    if node.is_buggy:
        return

    # The assignment also needs a complete test prediction file.
    try:
        test_rows = json.loads((root / "test.json").read_text(encoding="utf-8"))
        test_pred = read_index("/content/pred.json", "pred")
        if set(test_pred) != {row["id"] for row in test_rows}:
            raise ValueError("Test prediction IDs do not match test IDs")
        if not set(test_pred.values()) <= class_names:
            raise ValueError("Test prediction contains an unknown idol name")
    except (OSError, ValueError, KeyError, TypeError) as error:
        node.is_buggy = True
        node.analysis += f"\nTest output failed: {error}"


def save_run(cfg, journal):
    best_node = journal.get_best_node(only_good=True)
    if best_node is None:
        return
    Path("/content/best_solution.py").write_text(best_node.code, encoding="utf-8")
    for i, node in enumerate(journal.get_good_nodes()):
        Path(f"/content/good_solution_{i}.py").write_text(node.code, encoding="utf-8")


def main():
    journal = Journal()
    agent = Agent(cfg=cfg, journal=journal)
    interpreter = Interpreter()

    def exec_callback(code, reset_session=True):
        clear_previous_outputs("/content")
        return interpreter.run(code, reset_session=reset_session)

    while len(journal) < cfg.agent.steps:
        agent.step(exec_callback=exec_callback)
        save_run(cfg, journal)
        node = journal[-1]
        parent_step = "root" if node.parent is None else node.parent.step + 1
        print(
            f"step={node.step + 1} stage={node.stage_name} "
            f"parent={parent_step} buggy={node.is_buggy} "
            f"val_acc={node.metric:.6f}"
        )
        print(node.analysis)

    interpreter.cleanup_session()
    return journal


Agent._draft = _draft
Agent._debug = _debug
Agent._improve = _improve
Agent.parse_exec_result = parse_exec_result
