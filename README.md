# Predator Room Guard AI — Example Mini-Project

An example Unity + Python mini-project demonstrating how guard AI in a *Batman: Arkham Asylum*-style stealth room can progress from a classical **Behavior Tree** to a **lightweight JSON MLP**, and finally to a **PyTorch-to-ONNX tactical policy**. The idea of the project works with the "But Worse" methodology of developing complex software on a budget, but implementing approximations of the most important parts of the software, even if they do not resemble the archetype completely.

All three AI controllers share the exact same room geometry, `NavMeshAgent` locomotion, stealth/noise rules, and pillar-perching mechanic (`Space`), making it easy to compare architectures side-by-side.

---

## Repository Structure

```text
.
├── _PythonTraningScripts/
│   ├── train_guard_mlp.py              # Version 1: trains 5-input MLP -> flattened JSON weights
│   └── train_tactical_onnx.py          # Version 2: trains 10-input policy -> ONNX model
└── Assets/
    ├── Models/
    │   └── guard_tactical_policy.onnx  # Exported ONNX policy for Version 2
    ├── Scenes/
    │   └── PredatorRoom.unity
    ├── Scripts/
    │   ├── PlayerCubeMover.cs          # Movement, sprint noise, and pillar perching
    │   ├── SimpleGuardBT.cs            # Baseline: reactive Behavior Tree
    │   ├── NeuralGuardAI.cs            # Version 1: pure C# forward pass (JSON MLP)
    │   └── TacticalNeuralGuardAI.cs    # Version 2: Unity Inference Engine (ONNX)
    └── StreamingAssets/
        └── guard_mlp_weights.json      # Exported flattened weights for Version 1

```
