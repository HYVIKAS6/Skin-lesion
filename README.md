# Calibrated AI Skin Lesion Diagnosis System

Maharaja Institute of Technology Mysore · Computer Science and Engineering (Artificial Intelligence) · Team 27 · Semester 5 · 2026–2027  
Vikas H Y (4MH24CA058) and Srujan Bharadwaj S (4MH24CA052), guided by Prof. Saritha D.

This fully virtual academic application classifies dermoscopic JPEG and PNG images into the seven HAM10000 categories. The React/TypeScript website and Streamlit prototype use one PyTorch predictor, fitted temperature and gradient-based Grad-CAM implementation. Uploaded images are processed in memory. SQLite stores event timestamps and outcome categories. This research prototype cannot establish a diagnosis or guide treatment.

## Run the verified local bundle

Extract the project ZIP. Open PowerShell in the folder containing launch.py. Install Python 3.12 dependencies once. The local bundle includes the built React app, fitted checkpoint, calibration, evaluation figures and seven attributed demonstration images. The Git repository contains source code and aggregate documentation. For a source-only checkout, build the frontend and reproduce the artifacts using the commands below.

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-app.txt -r requirements-model.txt
& $py launch.py website
```

Open [the local website](http://127.0.0.1:8000). Select **Analyze Dermoscopic Image**, load an example, and run analysis. Inspect raw and calibrated confidence, all seven probabilities and the adjustable Grad-CAM overlay. Open **Model evaluation** for the measured class-wise results. In another PowerShell in the same folder, run the following to open [the Streamlit prototype](http://127.0.0.1:8501).

```powershell
.\.venv\Scripts\python.exe launch.py streamlit
```

Administration uses a bearer token. Set LESION_ADMIN_TOKEN in the server process environment to a strong private value before starting the website, then enter it in Administration. With no token, administrator access is disabled. LESION_ARTIFACTS, LESION_DATASET and LESION_DB optionally select alternate local locations. The default SQLite database is created under runtime on first launch. Existing version-zero databases migrate to version one at startup.

## Reproduce from source

Use Node.js with npm, Python 3.12, curl, and sufficient space for the 2.77 GB archive downloads plus extracted images. From the project root, install the Python packages above. Rebuild the frontend and train into a new artifact directory.

```powershell
npm.cmd ci --prefix frontend
npm.cmd run build --prefix frontend
& $py acquire.py --root dataset
& $py prepare.py --root dataset prepare --seed 42
& $py model.py train --dataset dataset --artifacts experiment --epochs 2 --batch-size 32 --threads 4 --seed 2026
& $py verify_heldout.py --dataset dataset --artifacts experiment
& $py prepare.py --root dataset readiness --checkpoint experiment/model.pt --calibration experiment/calibration.json
& $py prepare.py --root dataset demo --verified-test-only
$env:LESION_ARTIFACTS = (Resolve-Path experiment).Path
& $py launch.py website
```

The training command needs access to the published ImageNet weights on its first run. CPU training is supported. The delivered run used PyTorch 2.15.0+cpu, torchvision 0.29.0+cpu and the ImageNet MobileNetV3-Small weights. Individual timings depend on hardware. Training uses 224×224 RGB images, ImageNet normalization, training-only flips and rotations, inverse-square-root-frequency loss weights, a frozen feature extractor, and AdamW for the classification head. Validation negative log likelihood selects the checkpoint. A separate calibration partition fits a positive scalar temperature, which stays frozen for final testing. Optional U-Net segmentation was omitted from this experiment.

## Dataset and evaluation

Both image archives matched the MD5 values published for Harvard Dataverse HAM10000 V4. All 10,015 images decoded, and HAM10000 labels matched ISIC 2018 ground truth. The ISIC 2018 training images matched the Harvard JPEGs byte for byte. All 10,015 HAM10000 image IDs also occur in the larger ISIC 2019 training labels. No supplementary cohort was merged. [Harvard dataset](https://doi.org/10.7910/DVN/DBW86T) · [ISIC challenge releases](https://challenge.isic-archive.com/data/)

The split keeps each lesion and every identical decoded image within one partition. Two redundant image instances were detected. Split seed 42 produced 7,009 training, 1,002 validation, 1,002 calibration and 1,002 testing images. Test data retained its natural class imbalance. The local bundle includes the split manifest and split digest. **Patient-level separation is unverified. Different lesions belonging to one patient may occur in different partitions.** The public ISIC collection documents zero specified patients. [ISIC collection](https://api.isic-archive.com/collections/66/)

| Held-out measure | Result |
|---|---:|
| Accuracy | 70.96% |
| Macro precision / recall / F1 | 0.432 / 0.350 / 0.371 |
| Calibrated macro one-vs-rest ROC-AUC | 0.877 |
| Expected calibration error, raw / scaled | 7.78% / 4.32% |
| Fitted temperature | 0.758 |
| Median batch-one CPU forward pass | 10.14 ms |
| Checkpoint size | 6,220,323 bytes |

Melanoma recall was 50/111 (45.05%). The classifier recognized zero of the 11 dermatofibroma cases. A majority-class prediction would correctly label 671/1,002 images (66.97%). Full class-specific results, confusion matrix, reliability curves, and training history are provided in the evaluation dashboard. These results describe an internal academic experiment. Clinical validation, external-cohort testing and human usability studies remain outside the completed verification.

## Verification and project structure

- acquire.py and prepare.py acquire, audit and split actual images. Optional --isic-images audits another authorized directory for shared IDs and exact decoded-image matches.
- model.py and verify_heldout.py train the CNN, fit temperature, evaluate and regenerate genuine explanations. The recorded model and calibration hashes bind the verification evidence to the artifacts.
- api.py and inference_ui.py provide the FastAPI endpoints, SQLAlchemy-backed SQLite status, bounded upload validation and shared predictor.
- frontend contains the React/TypeScript Vite client. streamlit_app.py provides the second interface.
- Browser checks exercised six pages at 360, 390, 768, 1024 and 1440 px, including mobile result layout. Tested flows included upload, preview, removal, inference, the overlay control, evaluation and authenticated administration. Corrupt uploads, unsupported formats, oversized payloads, missing artifacts, disabled and unauthorized admin access, and a legacy database migration were checked separately. Streamlit AppTest exercised an actual prediction and Grad-CAM.
- tests contains executable runtime checks. Run verify_interfaces.py with two positional arguments specifying the artifact and prepared dataset directories. It requires httpx for FastAPI TestClient. The full source dataset is needed for the held-out sample check.
- Local demonstration images and the Grad-CAM example are for attributed, noncommercial academic use. Archive-specific metadata accompany the demo ZIP. HAM10000 © ViDIR Group, Department of Dermatology, Medical University of Vienna. [Tschandl, Rosendahl and Kittler (2018)](https://doi.org/10.1038/sdata.2018.161) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

The project follows the 15-page Milestone 1B synopsis and 12-slide presentation. Its original objectives cover dermoscopic dataset preparation, lightweight classification with visual explanations, and evaluation of performance and confidence reliability through an academic interface. The synopsis identifies the Sonune ensemble and Shiraz mobile architecture as supporting literature. Their published results are independent of the measured project results above. [Sonune et al.](https://doi.org/10.1109/ACCESS.2026.3684257) · [Shiraz et al.](https://doi.org/10.1109/SPICSCON69221.2025.11504196)
