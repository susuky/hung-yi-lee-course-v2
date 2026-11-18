"""Read the current interpreter and its PyTorch installation; no installation or device changes."""
import importlib.util, json, platform, sys
def observe():
    found=importlib.util.find_spec('torch') is not None
    r={'python':platform.python_version(),'executable':sys.executable,'torch_found':found}
    if found:
        import torch
        r.update(torch=torch.__version__,torch_file=torch.__file__,cuda_build=torch.version.cuda,cuda_available=torch.cuda.is_available())
        x=torch.tensor([[1.,2.],[3.,4.]])
        r.update(matrix_device=str(x.device),matrix_product=(x@x).tolist())
    return r
if __name__=='__main__':
    print(json.dumps(observe(),ensure_ascii=False,indent=2))
