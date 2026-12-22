import json
import numpy as np
import torch
import torch.nn as nn

rng = np.random.default_rng(42)
num_samples = 4000

dist_norm = rng.uniform(0.0, 1.5, size=num_samples)
angle_norm = rng.uniform(0.0, 1.5, size=num_samples)
has_los = rng.integers(0, 2, size=num_samples).astype(np.float32)
noise_norm = rng.uniform(0.0, 1.0, size=num_samples)
is_perched = rng.integers(0, 2, size=num_samples).astype(np.float32)

x_data = np.stack(
    [dist_norm, angle_norm, has_los, noise_norm, is_perched],
    axis=1
).astype(np.float32)

# 0 = Chase, 1 = Investigate, 2 = Patrol
y_labels = np.full(num_samples, 2, dtype=np.int64)

for i in range(num_samples):
    if is_perched[i] > 0.5:
        y_labels[i] = 2
    else:
        seen = (dist_norm[i] <= 1.0) and (angle_norm[i] <= 1.0) and (has_los[i] > 0.5)
        heard = (noise_norm[i] >= 0.55) and (dist_norm[i] <= 0.75)
        if seen or heard:
            y_labels[i] = 0
        elif (dist_norm[i] <= 1.15) and (noise_norm[i] > 0.15):
            y_labels[i] = 1

in_features = 5
hidden_size = 16
out_features = 3

model = nn.Sequential(
    nn.Linear(in_features, hidden_size),
    nn.ReLU(),
    nn.Linear(hidden_size, out_features)
)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
criterion = nn.CrossEntropyLoss()

x_tensor = torch.from_numpy(x_data)
y_tensor = torch.from_numpy(y_labels)

for _ in range(600):
    optimizer.zero_grad()
    logits = model(x_tensor)
    loss = criterion(logits, y_tensor)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    preds = logits.argmax(dim=1).numpy()
    accuracy = (preds == y_labels).mean()
    print(f"Final loss: {loss.item():.4f} | Train accuracy: {accuracy:.3f}")

w1_np = model[0].weight.detach().numpy()  # [16, 5]
b1_np = model[0].bias.detach().numpy()    # [16]
w2_np = model[2].weight.detach().numpy()  # [3, 16]
b2_np = model[2].bias.detach().numpy()    # [3]

weights_payload = {
    "inFeatures": in_features,
    "hiddenSize": hidden_size,
    "outFeatures": out_features,
    "w1": w1_np.reshape(-1).tolist(),
    "b1": b1_np.reshape(-1).tolist(),
    "w2": w2_np.reshape(-1).tolist(),
    "b2": b2_np.reshape(-1).tolist()
}

with open("guard_mlp_weights.json", "w", encoding="utf-8") as f:
    json.dump(weights_payload, f)

print("Saved flattened guard_mlp_weights.json")