from pathlib import Path
import json
from copy import deepcopy

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "assets/labs/conference_asr_separation_2020/cascaded_pit"

table1 = [
    {"method": "Energy fixed", "valid_db": 14.17, "test_db": 14.09, "different_percent": 48.8},
    {"method": "d-vector fixed", "valid_db": 15.18, "test_db": 14.88, "different_percent": 43.1},
    {"method": "x-vector fixed", "valid_db": 14.35, "test_db": 13.87, "different_percent": 41.5},
    {"method": "i-vector fixed", "valid_db": 14.50, "test_db": 14.10, "different_percent": 41.4},
    {"method": "PIT", "valid_db": 16.17, "test_db": 15.82, "different_percent": 1.4},
    {"method": "PIT labels L=100, fixed", "valid_db": 17.31, "test_db": 16.93, "different_percent": 1.4},
    {"method": "PIT labels L=80, fixed", "valid_db": 17.66, "test_db": 17.36, "different_percent": 1.4},
    {"method": "PIT-fixed-PIT", "valid_db": 17.99, "test_db": 17.74, "different_percent": 0},
]
table2 = [
    {"method": "TasNet-v2", "parameters_million": 8.8, "si_snri_db": 14.6, "sdri_db": 15.0, "author_reimplementation": False},
    {"method": "Conv-TasNet", "parameters_million": 5.1, "si_snri_db": 15.3, "sdri_db": 15.6, "author_reimplementation": False},
    {"method": "Prob-PIT", "parameters_million": 8.8, "si_snri_db": 15.9, "sdri_db": 16.2, "author_reimplementation": True},
    {"method": "Yang et al. cross-domain", "parameters_million": 10, "si_snri_db": 16.6, "sdri_db": 16.9, "author_reimplementation": False},
    {"method": "PIT-fixed", "parameters_million": 8.8, "si_snri_db": 17.1, "sdri_db": 17.4, "author_reimplementation": False},
    {"method": "PIT-fixed-PIT", "parameters_million": 8.8, "si_snri_db": 17.5, "sdri_db": 17.7, "author_reimplementation": False},
]
base = {
 "P01": {"cases": [
   {"name": "two speakers", "sources": [[1,-1,.5],[-.5,.5,-1]],
    "predicted": [[.8,-.7,.2],[-.3,.6,-.8]]},
   {"name": "three speakers", "sources": [[1,0],[0,1],[-1,-1]],
    "predicted": [[.1,.9],[-.8,-1.1],[.9,.2]]}],
   "dataset_mixtures": 4, "speaker_counts": [2,3]},
 "P02": {"sources": [[1,-1,2,-2],[-.5,1.2,-.8,.1]],
         "predicted": [[1.1,-.7,1.8,-2.2],[-.3,1,-.7,0]],
         "scales": [2.5,-2]},
 "P03": {"signals": [[[0,2,2,0],[1,1,1,1]],[[-1,0,0,0],[0,0,2,2]],
                     [[1,1,0,0],[1.5,0,0,0]]],
         "active_masks": [[[0,1,1,0],[1,1,1,1]],[[1,0,0,0],[0,0,1,1]],
                          [[1,1,0,0],[1,0,0,0]]],
         "embedding_pairs": [[[0,0],[4,4]],[[3.5,3.8],[.4,.2]],[[0,1],[1,0]]],
         "initial_centroids": [[0,0],[4,4]], "max_iterations": 6},
 "P04": {"labels_by_epoch": [[0,1,0,1,0,1],[1,1,0,0,0,1],[0,1,1,0,0,1],
                            [0,1,0,0,1,1],[0,1,0,0,1,1],[0,0,0,0,1,1]],
         "epoch_names": [1,2,3,4,5,6], "reference_epoch_index": 3,
         "boundary_coordinates": [-.1,-.05,0,.05,.1]},
 "P05": {"sources": [[[1,0],[0,1]],[[.6,-.2],[-.1,.8]],
                    [[-.8,.3],[.5,-.4]],[[.2,1.1],[.9,-.5]]],
         "initial_A": {"W1": [[.2,-.3],[.4,.1]],"b1":[.05,-.02],
                       "W2":[[.3,-.2,.1,.25],[-.15,.35,-.25,.2]],"b2":[.01,-.02,.03,-.01]},
         "initial_B": {"W1": [[-.25,.2],[.15,-.35]],"b1":[.02,.04],
                       "W2":[[.2,.1,-.3,.2],[.25,-.15,.2,-.1]],"b2":[-.01,.02,0,.03]},
         "learning_rate": .25, "phase_steps": [4,4,4], "label_snapshot_step": 2},
 "P06": {"table1": table1, "table2": table2, "reference_row": 4,
         "fig2_L":[1,10,20,30,40,50,60,70,80,90,100],
         "fig2_counts":[1848,692,453,395,206,100,113,62,0,63,47],
         "axis_implied_training_mixtures":20000,
         "fig2_labeled_scores":[{"L":40,"valid_db":17.56,"test_db":17.23},
                                {"L":80,"valid_db":17.66,"test_db":17.36},
                                {"L":100,"valid_db":17.31,"test_db":16.93}]}
}
custom = deepcopy(base)
custom["P01"]["cases"][0]["predicted"] = [[-.4,.2,-.7],[.7,-.8,.6]]
custom["P01"]["cases"][1]["predicted"] = [[-.9,-.8],[.8,-.1],[.2,.7]]
custom["P01"]["dataset_mixtures"] = 5
custom["P02"] = {"sources":[[.8,-.4,.5,-.9],[-.2,.7,-1,.5]],
                "predicted":[[-.1,.9,-.8,0],[.7,-.2,.3,-.8]],"scales":[1.5,-.5]}
custom["P03"]["embedding_pairs"] = [[[-1,0],[2,3]],[[1.8,2.6],[-.8,.1]],[[-.5,.8],[.3,-.2]]]
custom["P03"]["initial_centroids"] = [[-1,0],[2,3]]
custom["P03"]["signals"][2] = [[2,1,0,0],[1.5,1.5,0,0]]
custom["P03"]["active_masks"][2] = [[1,1,0,0],[1,1,0,0]]
custom["P04"]["reference_epoch_index"] = 5
custom["P04"]["labels_by_epoch"] = [[0,0,1,1,0,1],[1,0,1,0,0,1],[1,1,1,0,0,1],
                                    [1,0,0,0,1,1],[1,0,0,0,1,0],[1,0,0,0,1,0]]
custom["P04"]["boundary_coordinates"] = [-.2,-.02,0,.02,.2]
custom["P05"]["learning_rate"] = .4
custom["P05"]["phase_steps"] = [3,5,3]
custom["P05"]["label_snapshot_step"] = 1
custom["P05"]["initial_B"]["W1"] = [[-.1,.3],[.25,-.2]]
custom["P05"]["initial_B"]["b2"] = [.03,-.01,.02,0]
custom["P06"]["reference_row"] = 6
LAB.mkdir(parents=True, exist_ok=True)
for mode, data in [("default",base),("custom",custom)]:
    (LAB/f"inputs-{mode}.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("P01–P06 inputs written")
