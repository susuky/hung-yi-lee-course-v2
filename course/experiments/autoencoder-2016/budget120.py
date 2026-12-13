import importlib.util,pathlib
path=pathlib.Path('experiments/autoencoder-2016/train.py').resolve()
spec=importlib.util.spec_from_file_location('autoencoder_training',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.OUT=m.OUT/'budget120';m.OUT.mkdir(exist_ok=True)
m.CONFIG=m.CONFIG.copy();m.CONFIG['epochs']=120
m.CONFIG['followup_reason']='All four dev reconstruction curves were still descending at epoch 30. Continue a fixed 120-epoch budget with the same data, initialization, minibatch order, architecture and losses; retain the 30-epoch experiment separately.'
m.run()
