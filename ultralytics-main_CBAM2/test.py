import torch
from ultralytics.nn.modules.attention import CBAM

with torch.no_grad():
    x = torch.randn(1, 256, 80, 80)
    m = CBAM(256, reduction=16, pool_types=('avg','max','lse'), ca_backend='mlp',
             sa_kernel=7, sa_dilation=1, gate='sigmoid', droppath=0.05, residual=True)
    y = m(x)
    print(x.shape, '->', y.shape)  # expect identical
    # cheap throughput probe
    x = torch.randn(1, 256, 80, 80, device='cpu')
    m.eval()
    for _ in range(10):
        _ = m(x)
print("OK")
