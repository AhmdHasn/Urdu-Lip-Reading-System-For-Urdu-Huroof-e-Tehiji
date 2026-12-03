import torch

path = r"C:\Users\HP\Desktop\Final Year Project\MODEL_OUTPUTS\3DcnnBilstm_savedmodels\run_002_finetune_best.pth"

print("Loading checkpoint...")

ckpt = torch.load(
    path,
    map_location="cpu",
    weights_only=False
)

print("\n========== CHECKPOINT DETAILS ==========")

print("Epoch:", ckpt.get("epoch"))
print("Validation Accuracy:", ckpt.get("val_accuracy"))
print("Viseme Accuracy:", ckpt.get("val_viseme_accuracy"))
print("Validation Loss:", ckpt.get("val_loss"))

print("\n========== MODEL LAYERS ==========")

for key, value in ckpt["model_state_dict"].items():
    print(key, tuple(value.shape))

print("\n========== CLASS MAPPING ==========")
print("Character Classes:", len(ckpt["class_mapping"]))
print(ckpt["class_mapping"])

print("\n========== VISEME MAPPING ==========")
print("Viseme Groups:", len(ckpt["viseme_mapping"]))
print(ckpt["viseme_mapping"])

print("\n========== CHECK COMPLETE ==========")