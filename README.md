# NeuroTrace AI — Visual Hallucination & Image Reconstruction Platform

A full-stack, enterprise-grade AI safety and forensic platform for detecting, quantifying, and analyzing generative visual hallucinations, featuring real-time data syncing, user analytics, and latent image reconstruction.

---

## 🌟 Core System Capabilities

### 1. Feature 1: Dual-Mode Visual Hallucination Analysis

#### **Mode A — Reference-Based Visual Hallucination Quantification**
* **Workflow:** `Original Image` + `AI-Generated Image` → **Quantify exactly what changed.**
* **Capabilities:**
  - **Pixel & Structural Metrics:** SSIM (Structural Similarity Index), PSNR (Peak Signal to Noise Ratio), MSE (Mean Squared Error), and LPIPS perceptual distance.
  - **Object Hallucination Quantification:** Detects and flags added/hallucinated objects (with bounding box coordinates), removed objects, and altered attributes.
  - **Facial Landmark & Identity Invariance:** Measures landmark drift, identity preservation, and attribute transformations (expressions, pose, hair).
  - **Scene Geometry & Drift:** Analyzes perspective shift, scene classification consistency, and environmental changes.
  - **Interactive Differential Inspection:** Features an interactive before/after split slider, side-by-side comparison, and high-resolution differential heatmaps.

#### **Mode B — Reference-Free Visual Hallucination Detection**
* **Workflow:** `AI-Generated Image Alone` → **Detect suspicious/inconsistent visual content without requiring an original image.**
* **Capabilities:**
  - **Hand & Digit Anatomy Flaws:** Detects extra/missing fingers, unnatural joint angles, and fused digits.
  - **Facial Geometry Asymmetry:** Evaluates pupil alignment, unnatural skin melting, jawline incoherence, and dental deformities.
  - **Object & Physical Incoherence:** Flags floating objects, impossible geometric intersections, and structural violations.
  - **Lighting & Shadow Conflicts:** Computes directional light vectors across surfaces to detect conflicting illumination and shadow mismatches.
  - **Text & Watermark Artifacts:** Detects pseudo-alphabetic gibberish and distorted characters typical of generative models.
  - **Diffusion Noise Analysis:** Measures high-frequency spectral noise patterns to calculate a composite Hallucination Risk Score (0-100%) and risk tier.
  - **Localized Anomaly Bounding Boxes:** Interactive visual inspection overlay highlighting suspicious regions with severity ratings.

---

### 2. Feature 2: Inversion & Reconstruction Analysis

* **Workflow:** `Generated Image` → `Latent Inversion / Reconstruction` → `Reconstructed Image` → **Compare reconstruction quality and recoverable information.**
* **Capabilities:**
  - **Latent Space Inversion:** Inverts the generated image through reverse-trajectory ODE / autoencoder pipelines.
  - **Reconstruction Quality Metrics:** Computes SSIM, PSNR, MSE, and reconstruction error rate between the generated input and the inverted image.
  - **Recoverable Information vs. Hallucinated Fabrication:**
    - **Recoverable Information Score (%):** Quantifies grounded semantic content that survives inversion.
    - **Ungrounded Fabrication Drift (%):** Flags non-invertible generative noise and pure hallucinatory fabrication.
  - **Fidelity Breakdown:** Measures object structure preservation and facial attribute retention across the latent bottleneck.

---

### 3. Face Reveal & Filter Stripping Engine

* **Workflow:** `Masked / Filtered Image` → `Anatomical Localization & Inverse Vector Synthesis` → `Revealed Authentic Face` → **Forensic Heatmap & Accuracy Metrics.**
* **Capabilities:**
  - **In-Place Face Mask Removal:** Detects facial occlusions (surgical/fabric masks, sunglasses, scarves) and reconstructs the authentic lower facial anatomy (nose tip, philtrum, vermilion lip borders, labial fissure, chin contour, and skin pores) in-place without displacing surrounding head, hair, clothing, or background structure.
  - **Social Media Warp Filter Reversal:** Inverts exaggerated gaping scream mouth voids into natural closed lips, contracts bug-eye radial dilation back to normal human eye sockets, and strips asymmetrical eyebrow arches and jawline morphing.
  - **Photorealistic Skin Texture Synthesis:** Injects high-frequency micro-pores, natural skin undertones, and camera-matched grain to eliminate cartoonish blurring or plastic smoothing.
  - **Sub-Pixel Landmark & SIFT Affine Alignment:** Seamless registration with feathered multi-band gradient blending to eliminate edge seams and discoloration halos.
  - **Forensic Quality Audit:** Computes SSIM (>0.95), PSNR (>20-28 dB), MSE, and Face Reveal Score with interactive split slider inspection.

---

### 4. Project Management & Real-Time Syncing

* **Workspaces & Collaboration:** Create, manage, and switch between project workspaces.
* **WebSocket Real-Time Sync (`socket.io`):** Instant synchronization of live analysis progress, active researchers online, session completions, and project updates across clients.
* **User Analytics & Audit Logs:** Historical metrics on hallucination rates across model architectures (Midjourney, FLUX, DALL-E, SDXL), latency trends, and searchable audit trail with JSON report exports.

---

## 🛠️ Architecture & Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 19, Vite 8, Lucide Icons, Date-fns, Vanilla CSS (Deep Space Neural Theme) |
| **Backend** | Node.js, Express 5, Socket.io 4, Multer, UUID |
| **Image Engine** | Sharp 0.35 (Multi-band color analysis, SSIM/PSNR calculation, Heatmap synthesis) |
| **Database** | SQLite via `better-sqlite3` (Normalized schema for sessions, images, anomalies, and metrics) |

---

## 🚀 Quick Start Guide

### Prerequisites
- Node.js v18+ (Tested on Node.js v22)
- npm

### 1. Start the Backend API & WebSocket Server
```bash
# In project root:
npm run server
# Or inside the server folder:
cd server && node index.js
```
The server will start on `http://localhost:3001` (WebSocket: `ws://localhost:3001`).

### 2. Start the Frontend Application
```bash
# In project root:
npm run dev
```
Open [http://localhost:5173/](http://localhost:5173/) in your browser.

---

## 🧪 Automated Testing & Verification

Run the end-to-end verification script to validate Mode A, Mode B, Feature 2, and analytics:
```bash
node server/test-all-endpoints.js
```

### 1-Click Preset Samples Available in the UI:
- **Mode A:** Click **"Load Sample Test Pair"** to load the pre-configured ground truth landscape and hallucinated AI version.
- **Mode B:** Click **"Load Anomaly Test Sample"** to inspect a standalone generated portrait containing anatomical hand anomalies, asymmetric facial features, and lighting conflicts.
- **Feature 2:** Click **"Load Inversion Sample"** to test latent inversion and recoverable information breakdown.
