import torch, torch.nn as nn, torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from io import BytesIO
from PIL import Image
import numpy as np

# ===========================================================
# 1️⃣ App + CORS setup
# ===========================================================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://medicaldenoising.netlify.app",  # your frontend
        "*",  # (optional for testing)
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ===========================================================
# 2️⃣ Model architectures
# ===========================================================
class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels),
        )
    def forward(self, x):
        return x + self.block(x)

class DeepGenerator(nn.Module):
    def __init__(self, in_ch=1, base=32, num_res=4):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, base, 7, padding=3),
            nn.InstanceNorm2d(base),
            nn.ReLU(True),
            nn.Conv2d(base, base*2, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base*2),
            nn.ReLU(True),
            nn.Conv2d(base*2, base*4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base*4),
            nn.ReLU(True),
        )
        self.res = nn.Sequential(*[ResBlock(base*4) for _ in range(num_res)])
        self.up1 = nn.Sequential(
            nn.Conv2d(base*4, base*4*4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.InstanceNorm2d(base*4),
            nn.ReLU(True),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(base*4, base*2*4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.InstanceNorm2d(base*2),
            nn.ReLU(True),
        )
        self.final = nn.Sequential(nn.Conv2d(base*2, 1, 7, padding=3), nn.Tanh())
    def forward(self, x):
        e = self.enc(x)
        r = self.res(e)
        u = self.up1(r)
        u = self.up2(u)
        return self.final(u)

class FusionAttention(nn.Module):
    def __init__(self, in_channels=1, mid=32):
        super().__init__()
        self.conv = nn.Conv2d(2*in_channels, mid, 1)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid, max(1, mid//8), 1),
            nn.ReLU(True),
            nn.Conv2d(max(1, mid//8), mid, 1),
            nn.Sigmoid()
        )
        self.out = nn.Conv2d(mid, 1, 1)
    def forward(self, out1, out2, skip=None):
        x = torch.cat([out1, out2], dim=1)
        x = self.conv(x)
        att = self.fc(x)
        x = x * att
        x = self.out(x)
        if skip is not None:
            x = 0.8 * x + 0.2 * skip
        return x

class QuantumFilter(nn.Module):
    def __init__(self, channels=1, hidden=16):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, hidden, 3, padding=1)
        self.res = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.InstanceNorm2d(hidden),
            nn.ReLU(True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.InstanceNorm2d(hidden),
            nn.ReLU(True),
        )
        self.freq_real = nn.Parameter(torch.randn(1))
        self.freq_imag = nn.Parameter(torch.randn(1))
        self.out_conv = nn.Conv2d(hidden, channels, 3, padding=1)
    def forward(self, x):
        import torch.fft as fft
        x0 = F.relu(self.conv1(x))
        x0 = self.res(x0)
        X = fft.fft2(x0, norm='ortho')
        mask = torch.complex(self.freq_real, self.freq_imag)
        X = X * mask
        x_ifft = fft.ifft2(X, norm='ortho').real
        out = self.out_conv(x_ifft)
        return out + x

# ===========================================================
# 3️⃣ Load trained weights
# ===========================================================
checkpoint = torch.load("epoch_final.pth", map_location=device)

G1 = DeepGenerator().to(device)
G2 = DeepGenerator().to(device)
fusion = FusionAttention().to(device)
qf = QuantumFilter().to(device)

G1.load_state_dict(checkpoint["G1"])
G2.load_state_dict(checkpoint["G2"])
fusion.load_state_dict({k.replace("att.", "fc."): v for k, v in checkpoint["fusion"].items()})
qf.load_state_dict(checkpoint["qf"])

G1.eval(); G2.eval(); fusion.eval(); qf.eval()

# ===========================================================
# 4️⃣ Helper functions
# ===========================================================
def preprocess(img: Image.Image):
    img = img.convert("L").resize((256,256))
    arr = np.array(img).astype(np.float32)/255.0
    arr = arr*2 - 1
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
    return t

def postprocess(t: torch.Tensor):
    t = (t.clamp(-1,1)+1)/2
    img = (t.squeeze().detach().cpu().numpy()*255).astype(np.uint8)
    return Image.fromarray(img)

# ===========================================================
# 5️⃣ API route
# ===========================================================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(BytesIO(await file.read()))
    inp = preprocess(image)

    with torch.no_grad():
        q_in = qf(inp)
        out1 = G1(q_in)
        out2 = G2(q_in)
        fused = fusion(out1, out2, skip=inp)

    out_img = postprocess(fused)

    # convert to bytes
    buf = BytesIO()
    out_img.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")

# ===========================================================
# 6️⃣ Root
# ===========================================================
@app.get("/")
def home():
    return {"message": "✅ GAN-based MRI Denoising API is running successfully!"}
