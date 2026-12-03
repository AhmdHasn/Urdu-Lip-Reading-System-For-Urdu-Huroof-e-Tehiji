import torch
from model import load_model

CHECKPOINT = r"C:\Users\HP\Desktop\Final Year Project\MODEL_OUTPUTS\3DcnnBilstm_savedmodels\run_002_finetune_best.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

model, checkpoint = load_model(CHECKPOINT, device)

print("Checkpoint loaded successfully!")

# Dummy video: 20 frames, grayscale, 112x112
video = torch.randn(1, 20, 1, 112, 112).to(device)
lengths = torch.tensor([20])

with torch.no_grad():
    char_output, viseme_output = model(video, lengths)

print("Character output:", char_output.shape)
print("Viseme output:", viseme_output.shape)
print("GPU:", torch.cuda.get_device_name(0))

print("\nMODEL TEST PASSED!")