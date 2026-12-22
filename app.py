import os

@app.get("/debug")
def debug():
    return {
        "cwd": os.getcwd(),
        "files": os.listdir("."),
        "static_exists": os.path.exists("static"),
        "static_files": os.listdir("static") if os.path.exists("static") else None,
    }
    
    
import io
import torch
import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from safetensors.torch import load_file
from torchvision import utils as vutils
from huggingface_hub import hf_hub_download

app = FastAPI()

# ---------- model ----------
class Generator(torch.nn.Module):
    def __init__(self, nz=100, ngf=64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            torch.nn.BatchNorm2d(ngf * 8), torch.nn.ReLU(True),
            torch.nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            torch.nn.BatchNorm2d(ngf * 4), torch.nn.ReLU(True),
            torch.nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            torch.nn.BatchNorm2d(ngf * 2), torch.nn.ReLU(True),
            torch.nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            torch.nn.BatchNorm2d(ngf), torch.nn.ReLU(True),
            torch.nn.ConvTranspose2d(ngf, ngf // 2, 4, 2, 1, bias=False),
            torch.nn.BatchNorm2d(ngf // 2), torch.nn.ReLU(True),
            torch.nn.ConvTranspose2d(ngf // 2, 3, 4, 2, 1, bias=False),
            torch.nn.Tanh(),
        )
    def forward(self, z):
        return self.net(z)

model_path = hf_hub_download(
    repo_id="Welmia/welmia-face-1.0-3.6m-base",
    filename="model.safetensors",
)
netG = Generator().eval()
netG.load_state_dict(load_file(model_path))

# ---------- routes ----------
@app.get("/generate")
def generate_face(
    count: int = Query(1, ge=1, le=50),
    seed: int | None = Query(None),
):
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    z = torch.randn(count, 100, 1, 1, generator=gen)
    with torch.no_grad():
        img = netG(z)
    buffer = io.BytesIO()
    vutils.save_image(
        img,
        buffer,
        normalize=True,
        format="PNG",
        nrow=min(4, count),
        padding=4,
    )
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="image/png")

@app.get("/")
def index():
    return FileResponse("static/index.html")

@app.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
