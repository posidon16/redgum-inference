"""Compare Redgum to an explicitly supplied, trusted DeepSeek vision.py on CPU."""
import argparse
import importlib.util
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"server"))
import vision_input as vi


def compare(args, directory):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(args.threads)
    spec=importlib.util.spec_from_file_location("reference_vision",args.reference)
    reference=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    config=SimpleNamespace(vision_patch_size=14,vision_dim=1024,vision_n_heads=16,
                           vision_n_layers=32,vision_inter_dim=2816,vision_rope_theta=10000.,
                           vision_downsample_ratio=3,dim=5120)
    tensors=load_file(args.weights)
    with torch.device("meta"):
        tower=reference.ViT(config)
        projector=reference.Aligner(config)
    for model,prefix in [(tower,"vision."),(projector,"aligner.")]:
        state={k[len(prefix):]:v.float() if "norm" in k else v for k,v in tensors.items()
               if k.startswith(prefix)}
        model.load_state_dict(state,strict=True,assign=True)
    if args.image:
        item=vi.decode(args.image.read_bytes(),vi.FORMATS[args.mime])
        h,w=item.h,item.w
        patches=torch.frombuffer(bytearray(item.data),dtype=torch.bfloat16).view(-1,3,14,14)
    else:
        h,w=6,8
        patches=torch.randn(h*w,3,14,14,generator=torch.Generator().manual_seed(64)).bfloat16()
    inputs=directory/"patches"
    output=directory/"projected"
    patches.view(torch.int16).numpy().tofile(inputs)
    result=subprocess.run([str(ROOT/"build/bin/vision_encoder"),args.weights,str(h),str(w),inputs,
                           output,str(args.gpu),str(args.runs)],capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    times=[float(s) for s in result.stdout.splitlines()]
    with torch.inference_mode():
        start=time.monotonic()
        expected=projector(tower(patches,h,w),h,w)
        seconds=time.monotonic()-start
        expected=expected.float()
    print(f"CPU reference, {args.threads} threads, {seconds:.3f} s")
    actual=torch.from_numpy(np.fromfile(output,dtype="<i2")).view(torch.bfloat16).float().view_as(expected)
    cosine=torch.nn.functional.cosine_similarity(expected.flatten(),actual.flatten(),dim=0).item()
    error=(torch.linalg.vector_norm(expected-actual)/torch.linalg.vector_norm(expected)).item()
    print(f"patches {h}x{w}, cosine {cosine:.7f}, relative L2 {error:.5f}, first {times[0]:.2f} ms, "
          f"warm median {statistics.median(times[1:]):.2f} ms")
    if not (cosine>=0.995 and error<0.1):
        raise SystemExit("Projection outside the regression tolerance")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("reference",type=Path,help="Path to trusted upstream inference/vision.py")
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--runs",type=int,default=4)
    parser.add_argument("--threads",type=int,default=8)
    parser.add_argument("--image",type=Path)
    parser.add_argument("--mime",choices=vi.FORMATS,default="image/png")
    args=parser.parse_args()
    if args.runs<2 or args.threads<1:
        parser.error("Select at least two runs and one CPU thread")
    vi.verify(args.weights)
    with tempfile.TemporaryDirectory(dir=ROOT/"build") as directory:
        compare(args,Path(directory))
