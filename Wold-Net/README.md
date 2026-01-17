# Wold-Net: A Wold Decomposition Framework for Weakly Supervised Video Anomaly Detection

> **Note:** This repository contains the **core implementation** of the ICME submission **"Wold-Net"**. The full source code will be made publicly available upon acceptance.

## Theoretical Motivation: Why Wold Decomposition?

Video Anomaly Detection (VAD) faces the challenge of distinguishing anomalies from high-dynamic normal backgrounds that contain **massive temporal feature redundancy**. Existing methods often struggle to filter out this redundancy, leading to **feature entanglement** between normal and abnormal patterns.

Inspired by the **Wold Decomposition Theorem** in stochastic process theory, we propose a novel perspective for VAD to address redundancy and entanglement:

1.  **The Decomposition:** Any video dynamic sequence $X_t$ can be decomposed into two orthogonal components:
    * **Deterministic Component ($V_t$):** Represents predictable, inertia-driven normal events. This component effectively **absorbs the high-temporal redundancy** of the background (e.g., traffic flow), preventing it from interfering with detection.
    * **Stochastic Component ($\xi_t$):** Represents unpredictable, innovation-driven anomalies (e.g., accidents, sudden bursts) that are **non-redundant** and sparse.

2.  **The Mechanism:** Wold-Net enforces this theoretical decomposition through a dual-stream architecture with a **Hyperspherical Manifold Orthogonal Constraint**.
    * *Stream 1 (Deterministic):* Captures physical inertia and absorbs redundancy using large temporal kernels.
    * *Stream 2 (Stochastic):* Captures random innovations using small temporal kernels.

By enforcing orthogonality in the Hilbert space, Wold-Net effectively disentangles anomalies from complex backgrounds, treating anomalies as "a breakdown of inertia accompanied by stochastic bursts."

## Key Modules

We have encapsulated the core implementation of the Wold Decomposition logic into the following key modules:

**Core Wold-Net Architecture** (Section 3).
    * Constructs the *Deterministic Inertia Stream* and *Stochastic Response Stream*.
    * Implements the Wold decomposition logic via distinct temporal receptive fields.

**Structural Constraints** (Section 3.3 & 3.4).
    * `orthogonality_loss`: Enforces geometric independence between streams (Eq. 10).
    * `consistency_loss`: Enforces the "Inertia vs. Burst" joint detection criterion (Eq. 12).

**Optimization Loop**.
    * Demonstrates how the decomposition and classification objectives are jointly optimized.

## Performance & Efficiency

By structurally separating **feature redundancy** into the deterministic stream, Wold-Net eliminates unnecessary computation for the anomaly stream. It achieves State-of-the-Art (SOTA) performance while maintaining extreme efficiency, making it suitable for real-time edge deployment.

### 1. Accuracy (AUC)
Consistent with **Table I** in the paper:

| Dataset          | AUC (%)   |
| :--------------- | :-------- |
| **ShanghaiTech** | **98.04** |
| **UCF-Crime** | **88.78** |

### 2. Computational Efficiency
Consistent with **Table IV** in the paper (tested on RTX 3060):

| Metric | Value | Comparison |
| :--- | :--- | :--- |
| **Parameters** | **10.79 M** | ~69% fewer than VadCLIP |
| **Inference Time** | **2.21 ms** | ~16x faster than VadCLIP |
| **FLOPs** | **27.56 G** | ~56% fewer than RTFM |
| **Model Size** | **41.2 MB** | Ultra-lightweight |
