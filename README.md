# Predator Room Guard AI — Example Mini-Project

An example Unity + Python mini-project demonstrating how guard AI in a *Batman: Arkham Asylum*-style stealth room can progress from a classical **Behavior Tree** to a **lightweight JSON MLP**, and finally to a **PyTorch-to-ONNX tactical policy**. The idea of the project works with the "But Worse" methodology of developing complex software on a budget, but implementing approximations of the most important parts of the software, even if they do not resemble the archetype completely.

![Visual](Images/batmanGif.gif)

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


## 1. Unity Project

### Packages & Setup
* **AI Navigation** (`NavMeshAgent`) for obstacle-avoiding navigation around pillars.
* **Input System** (`Keyboard.current`) for player controls.
* **Unity Inference Engine** (`com.unity.ai.inference`) for running the Version 2 ONNX model at runtime.

### Player Controls & Mechanics (`PlayerCubeMover.cs`)
* **`WASD` / Arrow Keys:** Move around the predator room.
* **`Left Shift`:** Sprint (increases `CurrentNoiseRadius`).
* **`Space`:** Perch on / drop from a pillar (`IsPerchedOnPillar`), breaking guard pursuit and clearing active search targets.

### Guard AI Comparison Table
Keep only **one** guard controller component enabled at a time so scripts do not conflict over `NavMeshAgent.SetDestination`.

| Version | Script | Inputs | Actions | Runtime |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline** | `SimpleGuardBT.cs` | Range, FOV, raycast LoS, noise, `IsPerchedOnPillar` | `Chase`, `Investigate`, `Patrol` | C# Behavior Tree |
| **Version 1 (Basic NN)** | `NeuralGuardAI.cs` | 5 normalized features (`distNorm`, `angleNorm`, `hasLos`, `noiseNorm`, `isPerched`) | `0=Chase`, `1=Investigate`, `2=Patrol` | C# forward pass reading flattened 1D JSON weights |
| **Version 2 (Tactical NN)** | `TacticalNeuralGuardAI.cs` | 10 temporal/spatial features (adds previous frame, `signedAngleNorm`, decaying `sightMemory`) | `0=Chase`, `1=Flank`, `2=Investigate`, `3=Patrol` | `com.unity.ai.inference` (`Worker`) |

### Scene & Inspector Checklist
* Bake the `NavMesh` around pillar colliders.
* Assign non-empty **`Patrol Points`** on the active guard controller.
* Set **`Obstacle Mask`** to include pillars and walls so line-of-sight raycasts block properly.
* For **Version 1**, confirm **`Weights Loaded`** is checked in Play Mode.
* For **Version 2**, assign **`guard_tactical_policy.onnx`** to **`Policy Model Asset`**.

---

## 2. Python Part (`_PythonTraningScripts/`)

The Python scripts generate synthetic stealth/perch training data, train compact PyTorch networks, and export artifacts for Unity.

### Prerequisites
Install the required packages with: `pip install numpy torch onnx`

### Version 1: Flattened JSON MLP (`train_guard_mlp.py`)
Trains a `5 → 16 (ReLU) → 3` MLP on synthetic distance, angle, line-of-sight, noise, and perch states, then exports row-major 1D arrays (`w1`, `b1`, `w2`, `b2`) because Unity's `JsonUtility` does not support jagged arrays (`float[][]`).

* **Run:** `python _PythonTraningScripts/train_guard_mlp.py`
* **Output:** `guard_mlp_weights.json`
* **Destination:** `Assets/StreamingAssets/guard_mlp_weights.json`

### Version 2: Tactical ONNX Policy (`train_tactical_onnx.py`)
Trains a `10 → 32 (ReLU) → 24 (ReLU) → 4` policy over short synthetic episodes using prior-frame state, signed lateral angle, and decaying sight memory to choose between `Chase`, `Flank`, `Investigate`, and `Patrol`.

* **Run:** `python _PythonTraningScripts/train_tactical_onnx.py`
* **Output:** `guard_tactical_policy.onnx` (input: `obs` `[batch, 10]`, output: `action_logits` `[batch, 4]`)
* **Destination:** `Assets/Models/guard_tactical_policy.onnx`

---

## Troubleshooting

* **Guard stays on patrol in Version 1:** Verify `guard_mlp_weights.json` is in `Assets/StreamingAssets/` and `Weights Loaded` is `true` in Play Mode (re-export if the JSON still uses jagged arrays).
* **Guard only moves when seeing the player in Version 2:** Confirm **`Patrol Points`** is non-empty and on the baked `NavMesh`, and **`Policy Model Asset`** is assigned.
* **Guard still heads to the column after pressing `Space`:** Make sure no movement key is held during grapple arrival and that pursuit/search targets clear when `IsPerchedOnPillar` is `true`.
