from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
import torch, torchvision.transforms as T
from PIL import Image
import io, os

app = FastAPI()

# Load your model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.load("epoch_final.pth", map_location=device)
model.eval()

# Create temp folder
os.makedirs("uploads", exist_ok=True)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read())).convert("L").resize((256, 256))
    img_tensor = T.ToTensor()(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)

    out_image = T.ToPILImage()(output[0].cpu().clamp(0, 1))
    save_path = f"uploads/result.jpg"
    out_image.save(save_path)
    return FileResponse(save_path)
