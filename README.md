# Right Answer, Wrong Reason: Diagnosing and Breaking Shortcut Learning

An interactive deep learning explainer exploring shortcut learning, simplicity bias, worst-group accuracy, and mitigation strategies (Background Randomization, Group DRO, and Deep Feature Reweighting / DFR).

## Highlights
- **Section 1 — Real ResNet-18 Counterfactual & Occlusion Diagnostics:** Precomputed from a ResNet-18 trained on the Kaggle Wolf-Husky dataset (`karimalagamy/wolf-husky-classifier-dataset`) via [`offline_cnn/run_husky_wolf_cnn.py`](offline_cnn/run_husky_wolf_cnn.py).
- **Sections 2–4 — Live 2D JS MLP Playground & Phase-Transition Sweep:** Real 2-layer ReLU MLP running forward/backward passes in vanilla JavaScript (`js/data.js`, `js/mlp.js`, `js/viz.js`, `js/main.js`) with zero external dependencies.

## Run Locally
```bash
python3 -m http.server 8000
```
Then open `http://localhost:8000`.
