# EcoSort AI — Smart Waste Sorting Assistant

EcoSort AI is a local computer-vision application that detects selected recyclable waste in an image and classifies each detected object. It combines a class-agnostic PyTorch detector with a separate image classifier and presents the results in a Streamlit interface.

> **Experimental results:** reported values below come from the saved outputs of [`notebooks/01-notebook.ipynb`](notebooks/01-notebook.ipynb). They describe the experiments recorded in that notebook and should not be read as a guarantee of performance on arbitrary real-world images.

## Table of contents

- [Problem and objectives](#problem-and-objectives)
- [Key features](#key-features)
- [Project images](#project-images)
- [Machine learning pipeline](#machine-learning-pipeline)
- [Model performance](#model-performance)
- [Dataset and model information](#dataset-and-model-information)
- [Installation](#installation)
- [Use the application](#use-the-application)
- [Project structure](#project-structure)
- [Experimental notebook](#experimental-notebook)
- [Limitations and future work](#limitations-and-future-work)

## Problem and objectives

Waste sorting depends on recognizing an item before it can be routed to the right recycling stream. EcoSort AI explores a small, local vision pipeline for finding and identifying four item categories in uploaded or camera-captured images.

The project objectives are to:

- Detect waste objects in a full image.
- Classify each detected crop as glass bottle, paper cup, plastic bottle, or metal can.
- Show predicted labels, confidence values, object counts, and bounding boxes in an accessible local web app.
- Preserve a notebook-based experiment and use its existing checkpoints for inference.

## Key features

- Streamlit image upload and camera capture for JPG, JPEG, PNG, and WEBP.
- Two-stage inference using the existing detector and classifier checkpoints.
- Annotated output with category labels and bounding boxes.
- Per-object detector and classifier confidence, coordinates, and category counts.
- CPU inference, with CUDA selected automatically when available.
- Streamlit resource caching so model weights are loaded once per app process.

## Project images

The repository did not contain screenshots of the Streamlit homepage or upload screen. Those two entries are placeholders; capture the screens after launching the app and save them using the paths below. The annotated examples and classifier confusion matrix are actual outputs embedded in the experiment notebook and extracted into `assets/` without editing the notebook.

| Project view                 | Image                                                                                                   |
| ---------------------------- | ------------------------------------------------------------------------------------------------------- |
| Streamlit homepage           | **Screenshot pending:** save a real homepage screenshot as `assets/streamlit-home.png`.         |
| Image upload interface       | **Screenshot pending:** save a real upload/camera screen as `assets/streamlit-upload.png`.      |
| Annotated held-out example 1 | ![Notebook pipeline test example 1 with predicted bounding boxes](assets/annotated-test-example-01.jpg) |
| Annotated held-out example 2 | ![Notebook pipeline test example 2 with predicted bounding boxes](assets/annotated-test-example-02.jpg) |
| Annotated held-out example 3 | ![Notebook pipeline test example 3 with predicted bounding boxes](assets/annotated-test-example-03.jpg) |
| Annotated held-out example 4 | ![Notebook pipeline test example 4 with predicted bounding boxes](assets/annotated-test-example-04.jpg) |

More annotated examples are available as `assets/annotated-test-example-05.jpg` through `assets/annotated-test-example-08.jpg`. The images above are notebook evaluation outputs, not screenshots of the current Streamlit interface.

### Classifier confusion matrix

This is the actual classifier test-set confusion-matrix plot saved in the notebook (rows are true labels, columns are predictions).

![WasteClassifier test confusion matrix from the experiment notebook](assets/classifier-confusion-matrix.png)

To replace the screenshot placeholders, start the app, capture the real homepage and upload screen, and save them as `assets/streamlit-home.png` and `assets/streamlit-upload.png`. Do not use mock prediction results as screenshots.

## Machine learning pipeline

The detector is a class-agnostic, anchor-free, CenterNet-style network. It proposes boxes and objectness scores. Each detected box is square-cropped using the notebook's edge-padding behavior, then passed to a ResNet-style classifier. The classifier averages predictions over the original crop and its 90°, 180°, and 270° rotations. It returns the selected class and softmax confidence. The app draws these labels and boxes on the source image.

The four classes, in model output order, are `glass_bottle`, `paper_cup`, `plastic_bottle`, and `metal_can`. The detector itself does not predict those categories; category prediction comes from the second-stage classifier.

## Model performance

### Detector — validation set

The notebook reports detector validation precision, recall, F1, and AP@0.5 at the selected validation confidence threshold. The recorded detector loss is the **training loss** for that epoch; a validation loss was not reported. AP@0.5:0.95 was not reported.

| Metric                                      | Validation result |
| ------------------------------------------- | ----------------: |
| Precision                                   |             0.760 |
| Recall                                      |             0.486 |
| F1                                          |             0.593 |
| mAP@0.5 (AP50)                              |             0.514 |
| mAP@0.5:0.95                                |      Not reported |
| Validation loss                             |      Not reported |
| Training loss at epoch 4                    |             1.722 |
| Confidence threshold selected on validation |             0.549 |

| Detector configuration        | Recorded value                                                               |
| ----------------------------- | ---------------------------------------------------------------------------- |
| Architecture                  | `WasteDetector`, anchor-free CenterNet-style detector with feature pyramid |
| Detector input                | 256 × 256 pixels, aspect-preserving resize and gray padding                 |
| Classes predicted by detector | Class-agnostic objectness and boxes                                          |
| Training images used          | 1,800 sampled from 6,782 detector training images                            |
| Validation images             | 892                                                                          |
| Training epochs completed     | 4                                                                            |
| Best inference checkpoint     | `weights/detector.pt`                                                      |

### Classifier — held-out test set

Classifier metrics below are from the selected `WasteClassifier` evaluated by itself on 1,097 held-out object crops. They are **classifier-only metrics**, not two-stage pipeline metrics.

| Metric             | Test result |
| ------------------ | ----------: |
| Accuracy           |      0.5825 |
| Macro precision    |      0.5838 |
| Macro recall       |      0.5556 |
| Macro F1-score     |      0.5450 |
| Weighted precision |      0.5877 |
| Weighted recall    |      0.5825 |
| Weighted F1-score  |      0.5639 |
| Test images/crops  |       1,097 |

| Class          | Precision | Recall | F1-score | Support |
| -------------- | --------: | -----: | -------: | ------: |
| glass_bottle   |      0.50 |   0.66 |     0.57 |     264 |
| paper_cup      |      0.57 |   0.23 |     0.32 |     217 |
| plastic_bottle |      0.61 |   0.78 |     0.69 |     326 |
| metal_can      |      0.65 |   0.56 |     0.60 |     290 |

Confusion matrix (rows = true class, columns = predicted class; class order is shown in the header):

| True \ Predicted | glass_bottle | paper_cup | plastic_bottle | metal_can |
| ---------------- | -----------: | --------: | -------------: | --------: |
| glass_bottle     |          173 |        11 |             54 |        26 |
| paper_cup        |           82 |        49 |             45 |        41 |
| plastic_bottle   |           36 |        17 |            254 |        19 |
| metal_can        |           57 |         9 |             61 |       163 |

| Classifier configuration       | Recorded value                                                                         |
| ------------------------------ | -------------------------------------------------------------------------------------- |
| Architecture                   | `WasteClassifier`, small ResNet-style CNN                                            |
| Classifier input               | 128 × 128 pixels                                                                      |
| Number of classes              | 4                                                                                      |
| Selected validation macro F1   | 0.6035                                                                                 |
| Classifier training crops used | 4,800 sampled from 8,082 training crops                                                |
| Validation crops               | 1,029                                                                                  |
| Training epochs completed      | 5; best validation checkpoint selected at epoch 4                                      |
| Selected checkpoint            | `weights/wasteclassifier_best.pt`, copied to `weights/classifier.pt` for inference |
| Alternate evaluated model      | `MobileNetSmall`; validation macro F1 0.4884, not selected                           |

### Complete detector + classifier pipeline — held-out test photos

The notebook separately evaluated the complete pipeline on all 733 detector test photos (1,011 ground-truth objects). A match required box IoU ≥ 0.5. Pipeline detector precision/recall below are based on these matched boxes; end-to-end known-class success requires a matched box and the correct class. This result is not the classifier-only test accuracy above.

| Full-pipeline metric                      | Test result |
| ----------------------------------------- | ----------: |
| Test photos evaluated                     |   733 / 733 |
| Ground-truth objects                      |       1,011 |
| Predicted boxes                           |         687 |
| Detector precision at IoU ≥ 0.5          |      0.6972 |
| Detector recall at IoU ≥ 0.5             |      0.4738 |
| End-to-end success on known-class objects |      0.4280 |

The notebook does not report detector mAP@0.5:0.95 or a validation loss. These are not inferred from other metrics.

## Dataset and model information

The notebook's preparation code names the following public Kaggle dataset sources. It merges and converts the source data into classification crops and detector images/labels. The notebook records deterministic hash-based train/validation/test splitting. The project does not include a dataset license summary; check each source page for its current terms before redistributing source data.

| Source key    | Dataset slug                                                    | Source                                                                                                       |
| ------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `drinking`  | `arkadiyhacks/drinking-waste-classification`                  | [Kaggle dataset](https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification)                  |
| `vn`        | `mrgetshjtdone/vn-trash-classification`                       | [Kaggle dataset](https://www.kaggle.com/datasets/mrgetshjtdone/vn-trash-classification)                       |
| `household` | `alistairking/recyclable-and-household-waste-classification`  | [Kaggle dataset](https://www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification)  |
| `cups`      | `vencerlanz09/plastic-and-paper-cups-synthetic-image-dataset` | [Kaggle dataset](https://www.kaggle.com/datasets/vencerlanz09/plastic-and-paper-cups-synthetic-image-dataset) |
| `taco`      | `vencerlanz09/taco-dataset-yolo-format`                       | [Kaggle dataset](https://www.kaggle.com/datasets/vencerlanz09/taco-dataset-yolo-format)                       |

The recorded prepared split contains 8,082 classifier training crops, 1,029 validation crops, and 1,097 test crops. The detector split contains 6,782 training images, 892 validation images, and 733 test images. Training used capped subsets, as noted in the experiment tables. The notebook's validation found no unreadable images, but did record several detector label rows with normalized values outside the expected bounds; consult its validation output when interpreting results.

The detector and classifier are custom PyTorch CNNs defined in `wastesort/models.py`. Inference uses `weights/detector.pt` and `weights/classifier.pt`. The other files in `weights/` include classifier alternatives and resume-training checkpoints; the Streamlit app does not load resume checkpoints.

## Installation

The existing local environment used Python 3.13.14. Install a PyTorch and torchvision pair that is compatible with your Python version and hardware; the included requirements list the application packages and version floors.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Keep the existing checkpoint files under the project-root `weights/` directory with their current filenames. Do not rename or replace them. For CPU-only use, install the CPU PyTorch/torchvision builds compatible with your environment. For CUDA, follow the official PyTorch install selector and install matching builds.

## Use the application

From the project root, run:

```powershell
python -m streamlit run app.py
```

In the browser:

1. Choose **Upload an image** or **Take a photo**.
2. Select or capture a JPG, JPEG, PNG, or WEBP image and inspect the preview.
3. Select **Analyze image**.
4. Review the annotated image, detected object count, category counts, per-object detector/classifier confidence, and bounding-box coordinates.

If the detector finds no objects, the app displays a clear no-detection message. Model inference runs locally; CUDA is used when available and CPU otherwise.

## Project structure

```text
EcoSort AI/
├── app.py
├── requirements.txt
├── README.md
├── assets/
│   ├── annotated-test-example-01.jpg
│   ├── annotated-test-example-02.jpg
│   ├── annotated-test-example-03.jpg
│   ├── annotated-test-example-04.jpg
│   ├── annotated-test-example-05.jpg
│   ├── annotated-test-example-06.jpg
│   ├── annotated-test-example-07.jpg
│   ├── annotated-test-example-08.jpg
│   ├── classifier-confusion-matrix.png
│   └── README.md
├── notebooks/
│   └── 01-notebook.ipynb
├── wastesort/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── infer.py
│   └── models.py
└── weights/
    ├── classifier.pt
    ├── detector.pt
    ├── detector_resume.pt
    ├── mobilenetsmall_best.pt
    ├── mobilenetsmall_resume.pt
    ├── wasteclassifier_best.pt
    └── wasteclassifier_resume.pt
```

The current local `wastesort/data.py` is empty; the app uses the inference preprocessing code in `wastesort/infer.py`. `weights/` is ignored by the repository's `.gitignore`, so distribute or provide the required checkpoints separately when cloning the project.

## Experimental notebook

[`notebooks/01-notebook.ipynb`](notebooks/01-notebook.ipynb) contains the original dataset preparation, architecture and training experiments, validation and test evaluation, model selection, and exported metrics. It is preserved unchanged. The images in `assets/` are outputs extracted from that notebook.

## Limitations and future work

### Current limitations

- The application supports only the four trained categories and depends on the local checkpoint files.
- The classifier test accuracy was 58.25%; paper-cup recall was 0.23 in the recorded test report.
- The detector validation recall was 0.486, and full-pipeline end-to-end success on known-class test objects was 0.4280 in the notebook evaluation.
- The notebook's detector label validation recorded some out-of-range normalized box values.
- The checked-in app runtime does not include the notebook's dataset preparation or training modules; the local `wastesort/data.py` is empty.
- Homepage and upload-interface screenshots have not yet been captured.

### Possible future improvements

- Review and correct the out-of-range detector annotations, then repeat the training and held-out evaluation.
- Improve class balance and collect more representative examples, especially for paper cups.
- Evaluate on additional real-world photos and report consistent per-class and full-pipeline metrics.
- Capture genuine application screenshots and add them to `assets/`.
- Package the dataset preparation and training code separately if reproducible local retraining is needed.

## Acknowledgment

Project completed by **Gourab Das** under the guidance of **Professor Dr. Arpitam Chatterjee Sir**.
