from pathlib import Path
import json
from homework_examples import run
HERE=Path(__file__).resolve().parent
data=json.loads((HERE/"data.json").read_text(encoding="utf-8"))
result=run(data,HERE.parents[2])
(HERE/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
summary={
 "groups":list(result),
 "dnn":[result["dnn_step"]["parameter_count"],result["dnn_step"]["before"]["mean_loss"],result["dnn_step"]["after"]["mean_loss"]],
 "map_differences":len(result["map_versions"]["differences"]),
 "remapped_score":[result["map_versions"]["score_a"],result["map_versions"]["score_b"],result["map_versions"]["score_using_unconverted_weights"]],
 "joint_feature_size":result["joint_feature_example"]["dimension"],
 "viterbi":result["viterbi_example"]["dynamic_program"]["best"],
 "hinge":[result["loss_augmented"]["hinge"],result["loss_augmented"]["after_hinge"]],
 "perceptron":[result["perceptron_trace"]["mistakes"],result["perceptron_trace"]["nonzero_weight_changes"],result["perceptron_trace"]["weights"]],
 "phone_sequence":result["phone_sequence"]["output"],
 "edit_distance":result["edit_distance"]["distance"],
 "bigram_winners":[result["five_option_bigram"]["prefix_winner"],result["five_option_bigram"]["whole_sentence_winner"]],
 "class_softmax_loss":result["class_softmax"]["loss"],
 "rnn":[result["rnn_step"]["parameter_count"],result["rnn_step"]["before"]["mean_loss"],result["rnn_step"]["after"]["mean_loss"]],
 "sample":{k:v for k,v in result["original_sample_score"].items() if k!="predictions"}
}
print(json.dumps(summary,ensure_ascii=False))
