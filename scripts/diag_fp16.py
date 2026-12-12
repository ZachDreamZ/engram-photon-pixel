import sys, glob, torch
sys.path.insert(0, '.')
from pixel import PixelForCausalLM

ckpt = sys.argv[1] if len(sys.argv) > 1 else '/kaggle/working/runs/300m_v4_moe_254k_pretrain/last'
m = PixelForCausalLM.from_pretrained(ckpt).cuda().train()
hi = {}
def hk(name):
    def _fn(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        if isinstance(t, torch.Tensor) and t.numel() > 0:
            v = float(t.detach().float().abs().max().item())
            if v > hi.get(name, -1.0):
                hi[name] = v
    return _fn
for n, mod in m.named_modules():
    if n:
        mod.register_forward_hook(hk(n))

# Load real corpus bytes if available
files = sorted(glob.glob('/kaggle/working/data/sota_1gb/*.txt'))
if files:
    raw = open(files[0], 'rb').read(2 * 1536)
    x = torch.tensor(list(raw[:2*1536]), dtype=torch.long, device='cuda').view(2, 512, 3)
else:
    x = torch.randint(0, 256, (2, 512, 3), device='cuda')

with torch.amp.autocast('cuda', dtype=torch.float16):
    loss = m(pixel_values=x, labels=x, chunked_loss_bytes=2048, z_loss=1e-4)
print('LOSS_FP16:', float(loss.loss.item()))
with torch.amp.autocast('cuda', enabled=False):
    loss32 = m(pixel_values=x, labels=x, chunked_loss_bytes=2048, z_loss=1e-4)
print('LOSS_FP32:', float(loss32.loss.item()))
print('TOP 20 MAX ABS ACTIVATIONS:')
for n, v in sorted(hi.items(), key=lambda kv: kv[1], reverse=True)[:20]:
    print(f'{v:12.2f}  {n}')
