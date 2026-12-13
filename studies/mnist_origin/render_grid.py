"""Render the first twelve generated examples from the first evaluation batch."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from evaluate import sample
from train import Endpoint, SEEDS, torch


@torch.inference_mode()
def grid(root,out):
    torch.set_num_threads(2)
    net=Endpoint().eval()
    ck=torch.load(root/f"{SEEDS[0]}.pt",map_location="cpu",weights_only=True)
    assert ck["target"]=="paired_x1"
    net.load_state_dict(ck["weights"])
    seed=145004
    init=torch.randn((256,784),generator=torch.Generator().manual_seed(seed))
    page=Image.new("L",(800,8*66+12),255)
    draw=ImageDraw.Draw(page)
    for j,(b,mode) in enumerate((b,m) for b in (8,16) for m in ("fixed","euler","ab2","fresh")):
        x=sample(net,init,[i/b for i in range(b)],mode,seed)
        draw.text((8,30+66*j),f"{b} {mode}",fill=0)
        for i,im in enumerate(x[:12]):
            pixels=((im.clamp(-1,1)+1)*127.5).round().byte().reshape(28,28)
            page.paste(Image.fromarray(pixels.numpy()).resize((56,56),Image.Resampling.NEAREST),(80+i*60,10+j*66))
    page.save(out/"examples.png")


if __name__=="__main__":
    grid(Path(sys.argv[1]),Path(sys.argv[2]))
