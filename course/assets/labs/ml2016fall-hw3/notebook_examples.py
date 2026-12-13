"""Editable notebook examples; original frozen results are left untouched."""
from hw3_examples import (rgb_layout,softmax_example,pseudo_selection,wrong_pseudo_label,
    conv_pool_example,autoencoder_example,transfer_example,code_geometry,
    validation_and_submission,model_sizes,plain)
DEFAULT={"softmax_logits":[-0.5108256237659907,-1.2039728043259361,-2.3025850929940455],
    "softmax_target":1,"softmax_eta":0.2,"pseudo_threshold":0.75,"pseudo_top_k":2,
    "unlabelled_weight":0.5,"wrong_pseudo_eta":0.4,"conv_eta":0.1,"autoencoder_eta":0.2,
    "finetune_eta":0.1,"validation_threshold":0.8}
def evaluate_notebook(config=None):
    c={**DEFAULT,**(config or {})}
    return plain({
        "rgb_layout":rgb_layout(),
        "softmax":softmax_example(c["softmax_logits"],c["softmax_target"],c["softmax_eta"]),
        "pseudo_selection":pseudo_selection(c["pseudo_threshold"],c["pseudo_top_k"],c["unlabelled_weight"]),
        "wrong_pseudo_label":wrong_pseudo_label(c["wrong_pseudo_eta"]),
        "conv_pool":conv_pool_example(c["conv_eta"]),
        "autoencoder":autoencoder_example(c["autoencoder_eta"]),
        "transfer":transfer_example(c["autoencoder_eta"],c["finetune_eta"]),
        "code_geometry":code_geometry(),
        "validation_submission":validation_and_submission(c["validation_threshold"]),
        "model_sizes":model_sizes()})
