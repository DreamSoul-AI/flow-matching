"""Small unconditional CPU endpoint predictor. No velocity training target."""
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA = Path(".shared/data/MNIST/raw")
SEEDS = (143100, 143101, 143102)


def images(split):
    buf = (DATA / (split + "-images-idx3-ubyte")).read_bytes()
    count = {"train": 60000, "t10k": 10000}[split]
    assert struct.unpack(">4I", buf[:16]) == (2051, count, 28, 28)
    data = np.frombuffer(buf, dtype=np.uint8, offset=16).reshape(count, 784)
    return torch.from_numpy(data.copy()).float().div_(127.5).sub_(1), hashlib.sha256(buf).hexdigest()


class Endpoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(800, 256), nn.SiLU(), nn.Linear(256, 256),
                                  nn.SiLU(), nn.Linear(256, 784))

    def forward(self, x, t):
        return self.body(torch.cat((x, t.expand(len(x),16)), 1))


def train(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    data, digest = images("train")
    for seed in SEEDS:
        start = time.perf_counter()
        torch.manual_seed(seed)
        model = Endpoint()
        opt = torch.optim.AdamW(model.parameters(), lr=.002)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000, eta_min=.0001)
        history = []
        for i in range(3000):
            x1 = data[torch.randint(len(data), (128,))]
            t = torch.rand(128, 1)
            xt = (1-t)*torch.randn_like(x1) + t*x1
            loss = (model(xt,t)-x1).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if i in (0, 499, 1499, 2999):
                assert torch.isfinite(loss)
                history.append(loss.item())
        file = out / f"{seed}.pt"
        torch.save(dict(target="paired_x1", weights=model.state_dict()), file)
        record = dict(seed=seed, train_sha256=digest, weights_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                      seconds=time.perf_counter()-start, torch=torch.__version__, numpy=np.__version__,
                      params=sum(p.numel() for p in model.parameters()), losses=history)
        (out / f"{seed}.json").write_text(json.dumps(record,indent=2))
        print(record,flush=True)


if __name__ == "__main__":
    train(Path(sys.argv[1]))
