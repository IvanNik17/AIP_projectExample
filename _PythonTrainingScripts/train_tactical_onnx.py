import numpy as np
import torch
import torch.nn as nn

rng = np.random.default_rng(101)
num_episodes = 800
steps_per_ep = 25

X_list = []
y_list = []

# Actions: 0 = Chase, 1 = Flank, 2 = Investigate, 3 = Patrol
for _ in range(num_episodes):
    prev_dist = float(rng.uniform(0.1, 1.5))
    prev_los = float(rng.integers(0, 2))
    prev_noise = float(rng.uniform(0.0, 1.0))
    sight_mem = 0.0

    for _ in range(steps_per_ep):
        dist_norm = float(np.clip(prev_dist + rng.normal(0.0, 0.15), 0.0, 1.5))
        angle_norm = float(rng.uniform(0.0, 1.5))
        signed_angle_norm = float(rng.uniform(-1.0, 1.0))
        has_los = float(rng.integers(0, 2))
        noise_norm = float(rng.uniform(0.0, 1.0))
        is_perched = float(rng.choice([0.0, 0.0, 0.0, 1.0]))

        seen = (dist_norm <= 1.0) and (angle_norm <= 1.0) and (has_los > 0.5)
        heard = (noise_norm >= 0.55) and (dist_norm <= 0.75)

        if seen or heard:
            sight_mem = 1.0
        else:
            sight_mem = max(0.0, sight_mem - 0.25)

        features = np.array([
            dist_norm,
            angle_norm,
            has_los,
            noise_norm,
            is_perched,
            prev_dist,
            prev_los,
            prev_noise,
            signed_angle_norm,
            sight_mem
        ], dtype=np.float32)

        if is_perched > 0.5:
            action = 3  # Patrol when player perches on pillar
        elif seen and dist_norm > 0.45 and abs(signed_angle_norm) > 0.25 and prev_los < 0.5:
            action = 1  # Flank when spotting player at medium range after losing sight
        elif seen or heard:
            action = 0  # Chase
        elif sight_mem > 0.2 or (dist_norm <= 1.15 and noise_norm > 0.15):
            action = 2  # Investigate recent cue
        else:
            action = 3  # Patrol

        X_list.append(features)
        y_list.append(action)

        prev_dist = dist_norm
        prev_los = has_los
        prev_noise = noise_norm

X = np.stack(X_list, axis=0)
y = np.array(y_list, dtype=np.int64)

model = nn.Sequential(
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 24),
    nn.ReLU(),
    nn.Linear(24, 4)
)

opt = torch.optim.Adam(model.parameters(), lr=5e-3)
loss_fn = nn.CrossEntropyLoss()

X_t = torch.from_numpy(X)
y_t = torch.from_numpy(y)

for _ in range(800):
    opt.zero_grad()
    logits = model(X_t)
    loss = loss_fn(logits, y_t)
    loss.backward()
    opt.step()

with torch.no_grad():
    acc = (logits.argmax(dim=1).numpy() == y).mean()
    print(f"Loss: {loss.item():.4f} | Accuracy: {acc:.3f}")

model.eval()
dummy_input = torch.randn(1, 10, dtype=torch.float32)
torch.onnx.export(
    model,
    dummy_input,
    "guard_tactical_policy.onnx",
    input_names=["obs"],
    output_names=["action_logits"],
    dynamic_axes={"obs": {0: "batch"}, "action_logits": {0: "batch"}},
    opset_version=17
)
print("Exported guard_tactical_policy.onnx")