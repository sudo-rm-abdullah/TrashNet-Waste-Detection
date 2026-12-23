# TACO Waste Detection — Dataset Engineering & Annotation Toolkit

A dataset-engineering and annotation-quality project built around the **Trash Annotations in Context (TACO)** dataset. This repository audits a 59-class YOLO-format dataset, converts polygon-based segmentation annotations into object-detection bounding boxes, analyses class imbalance and fragmented broken-glass labels, and provides interactive tools for manual annotation correction and verification.

The work focuses on a practical computer-vision problem: preparing consistent, inspectable labels for downstream object detection while preserving the original segmentation annotations.

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Annotation Format](https://img.shields.io/badge/Labels-YOLO%20Detection-orange)](https://docs.ultralytics.com/datasets/detect/)
[![Dataset](https://img.shields.io/badge/Dataset-TACO-2E8B57)](http://tacodataset.org/)

> **Project scope:** This repository documents dataset preparation, annotation conversion, quality analysis, and annotation-tool prototyping. It does not contain a trained object-detection model or claim detector accuracy, mAP, precision, or recall.

---

## Contents

1. [Project Overview](#project-overview)
2. [Objectives](#objectives)
3. [Repository Structure](#repository-structure)
4. [Dataset Overview](#dataset-overview)
5. [Technical Workflow](#technical-workflow)
6. [Polygon-to-Bounding-Box Conversion](#polygon-to-bounding-box-conversion)
7. [Class Distribution and Annotation Policy](#class-distribution-and-annotation-policy)
8. [Broken-Glass Case Study](#broken-glass-case-study)
9. [Interactive Annotation and Verification](#interactive-annotation-and-verification)
10. [Experimental Results](#experimental-results)
11. [Technical Interpretation](#technical-interpretation)
12. [Setup and Execution](#setup-and-execution)
13. [Output Artifacts](#output-artifacts)
14. [Limitations and Quality Considerations](#limitations-and-quality-considerations)
15. [Next Steps](#next-steps)
16. [References](#references)

---

## Project Overview

TACO is an image dataset of litter in natural environments. Its annotations describe waste objects using segmentation polygons and a taxonomy of waste categories. For object-detection workflows, polygon annotations can be converted into axis-aligned bounding boxes, but that conversion is not merely a file-format change: it changes the geometric representation and may discard useful shape information.

This project builds a repeatable preparation workflow around four tasks:

1. **Dataset audit:** inspect split sizes, label-file coverage, annotation counts, class identifiers, and annotation-policy requirements.
2. **Geometric conversion:** transform YOLO segmentation polygons into YOLO detection boxes without overwriting source labels.
3. **Annotation analysis:** measure class frequency and investigate classes whose annotation semantics may require grouping or manual review.
4. **Manual correction:** load existing labels, draw or revise boxes, assign one of the 59 classes, save corrected labels, and visually verify the result.

The repository is organised as a sequence of Jupyter notebooks. The notebooks include both completed data-analysis workflows and archived UI prototypes; the working annotation and verification workflow is documented separately from early experiments.

---

## Objectives

- Audit a 59-class TACO dataset exported in YOLO format.
- Confirm image/label coverage and count annotated instances for each split.
- Define a class-level annotation policy using `INDIVIDUAL`, `GROUP`, and `REVIEW` strategies.
- Convert segmentation polygons to detection boxes using normalized coordinates.
- Preserve original segmentation labels and write converted labels to a separate detection workspace.
- Identify class imbalance and classes with many instances in a single image.
- Investigate the annotation semantics of **Broken glass**, where multiple nearby fragments may represent one physical litter event.
- Build an interactive annotation tool with class selection, box drawing, deletion, clearing, and label saving.
- Validate saved YOLO labels and generate image overlays for human inspection.

---

## Repository Structure

```text
taco_waste_detection/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── 01_dataset_audit_and_annotation_policy.ipynb
├── 02_polygon_to_bbox_conversion_and_viz.ipynb
├── 03_class_distribution_and_broken_glass_analysis.ipynb
├── 04_annotation_tool_and_verification.ipynb
└── 05_archive_ui_prototypes.ipynb
```

### Notebooks

| Notebook | Purpose | Main outputs |
|---|---|---|
| `01_dataset_audit_and_annotation_policy.ipynb` | Dataset integrity audit and class-level annotation strategy | `actual_annotation_audit.csv`, `annotation_policy.csv` |
| `02_polygon_to_bbox_conversion_and_viz.ipynb` | Polygon-to-box conversion, visual checks, and batch processing | `detection/labels/`, `detection_conversion_report.csv` |
| `03_class_distribution_and_broken_glass_analysis.ipynb` | Class-frequency analysis and broken-glass fragmentation study | Class summaries, review queue, grouped-fragment visualizations |
| `04_annotation_tool_and_verification.ipynb` | Interactive YOLO annotation/correction and verification | Corrected `.txt` labels and rendered verification images |
| `05_archive_ui_prototypes.ipynb` | Earlier Gradio, ipycanvas, and HTML canvas experiments | Prototype implementations and development history |

---

## Dataset Overview

The experiments use a YOLOv11-format export of TACO with 59 classes.

### Dataset split audit

| Split | Images with labels | Label files | Annotated instances |
|---|---:|---:|---:|
| Train | 1,049 | 1,049 | 3,322 |
| Validation | 250 | 250 | 854 |
| Test | 200 | 200 | 606 |
| **Total** | **1,499** | **1,499** | **4,782** |

The audit confirms one label file for each image in the three splits reported by the notebook. The total of 4,782 is the number of annotation instances, not the number of unique objects across all possible dataset versions.

### Class taxonomy

Class names and class IDs are loaded from the dataset's `data.yaml` rather than manually hard-coded in the main audit workflow. The 59-class taxonomy includes, among others:

- Glass and metal: Broken glass, Glass bottle, Glass cup, Glass jar, Drink can, Food Can, Scrap metal.
- Plastics: Clear plastic bottle, Plastic film, Plastic bag, Plastic lid, Plastic straw, Other plastic.
- Paper and cartons: Normal paper, Magazine paper, Corrugated carton, Drink carton, Pizza box, Wrapping paper.
- Other litter: Cigarette, Battery, Food waste, Shoe, Rope - strings, Unlabeled litter.

The full class mapping should be taken from the `data.yaml` distributed with the dataset version used in the experiment. This prevents class-index drift when the dataset export changes.

### Expected dataset layout

The notebooks were developed against a local/Google Drive dataset directory with this structure:

```text
TACO.v1-version-1.yolov11/
│
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
│
├── detection/
│   └── labels/
│
└── manual_review/
    └── broken_glass/
```

The `detection/` and `manual_review/` directories are generated workspaces. They are not part of the original source split structure.

---

## Workflow

### 1. Dataset audit

The first notebook reads the dataset configuration and checks each split. It records:

- Number of images and label files.
- Number of valid annotation instances.
- Class IDs and their corresponding class names.
- Per-class annotation frequency.
- Whether the split has image/label coverage expected by the workflow.

The audit exports a dataset-level CSV and creates a policy table for all 59 classes.

A model can only learn the annotation convention represented in its training data. If the same physical concept is labelled as one object in some images and as many fragments in others, the detector receives contradictory supervision. Dataset auditing therefore precedes model training.

### 2. Annotation policy

The policy notebook assigns one of three strategies to each class:

| Strategy | Meaning | Example rationale |
|---|---|---|
| `INDIVIDUAL` | Annotate each physical object as a separate instance | A bottle, can, battery, or cigarette is normally a distinct object |
| `GROUP` | Represent a spatially connected collection as one group | Nearby fragments of the same broken-glass event may be grouped |
| `REVIEW` | Inspect the class before fixing a final annotation rule | Fragmented or material-like categories can have ambiguous boundaries |

The generated policy summary is:

| Strategy | Number of classes |
|---|---:|
| INDIVIDUAL | 50 |
| REVIEW | 8 |
| GROUP | 1 |
| **Total** | **59** |

This policy is a proposed annotation convention for this project, not an official TACO taxonomy rule. It should be reviewed by annotators and applied consistently before producing a final training set.

### 3. Polygon-to-box conversion

The second notebook converts each segmentation polygon into an axis-aligned bounding box. The original segmentation labels are preserved. Converted detection labels are written to a separate `detection/labels/` directory.

For a normalized polygon with vertices:

\[
P = \{(x_i,y_i)\}_{i=1}^{n}, \quad x_i,y_i \in [0,1]
\]

the bounding-box coordinates are:

\[
x_{\min} = \min_i x_i,\qquad y_{\min} = \min_i y_i
\]

\[
x_{\max} = \max_i x_i,\qquad y_{\max} = \max_i y_i
\]

The YOLO detection representation is then:

\[
x_c = \frac{x_{\min}+x_{\max}}{2}, \quad
y_c = \frac{y_{\min}+y_{\max}}{2}
\]

\[
w = x_{\max}-x_{\min}, \quad
h = y_{\max}-y_{\min}
\]

The output line follows the YOLO detection format:

```text
class_id x_center y_center width height
```

All coordinates remain normalized to the image width and height.

### 4. Conversion validation

The conversion workflow checks the polygon structure, computes the bounding box, and visualizes converted boxes over the source image. Batch conversion records the number of processed files, converted polygons, created boxes, and malformed annotations.

The workflow also tests images with multiple objects to ensure that each valid polygon produces a corresponding detection box and that class IDs are retained.

### 5. Class distribution and difficult-class analysis

The third notebook counts annotation instances by class and by image. It identifies classes that are rare globally and classes that produce many annotations within a single image.

This analysis is particularly useful for:

- Identifying long-tail class imbalance.
- Finding annotation-heavy images that need visual inspection.
- Distinguishing true object multiplicity from over-fragmented annotation.
- Creating a targeted manual-review queue.

### 6. Annotation correction and verification

The fourth notebook contains the working annotation-tool implementation and a verification workflow. It loads the 59 class names from `data.yaml`, reads existing YOLO labels, and supports manual box creation and correction.

The tool is designed around a non-destructive workflow: corrected annotations are saved in a review workspace rather than silently overwriting the original labels. The verification script checks label structure and renders boxes over the source image so that coordinate or class mistakes can be detected visually.

---

## Polygon-to-Bounding-Box Conversion

A segmentation polygon describes an object's visible contour. A detection box describes only the smallest axis-aligned rectangle enclosing that contour.

<details>
<summary><strong>Representation example</strong></summary>

A polygon label can contain a variable number of normalized coordinate pairs:

```text
class_id x1 y1 x2 y2 x3 y3 ... xn yn
```

The converted detection label contains exactly five values:

```text
class_id x_center y_center width height
```

</details>

### Conversion properties

- **Class preservation:** the original class ID is retained.
- **Normalization:** coordinates are expressed relative to image dimensions.
- **Axis alignment:** the generated box is aligned with the image axes.
- **Multiple instances:** each valid polygon is converted independently.
- **Source preservation:** original segmentation label files are not modified.
- **Auditability:** conversion statistics are written to a CSV report.

### What conversion does not preserve

The bounding box does not preserve the object's contour, orientation, holes, or fine shape. For irregular objects such as plastic film or broken glass, the box can contain substantial background area. This is expected when converting segmentation labels to detection labels, but it can reduce localization specificity compared with segmentation.

---

## Class Distribution and Annotation Policy

The class-distribution notebook uses the class mapping in `data.yaml` and counts each annotation instance in the training labels. It also builds an image-to-class count table, making it possible to find images with unusually high instance counts.

A class with few annotations may be difficult for a detector to learn, but raw instance count is not the only factor. The number of distinct images, visual diversity, object scale, occlusion, and consistency of the labels also affect learnability.

For this reason, the project does not treat class frequency as a complete measure of dataset quality. It combines quantitative counts with targeted visual review.

---

## Broken-Glass Case Study

Broken glass is the central annotation-policy case study because the source labels can represent individual fragments rather than one coherent litter event. Treating every tiny shard as an independent detection may produce many small boxes and inconsistent semantic targets.

### Dataset-level findings

The training-label audit identified:

| Measure | Result |
|---|---:|
| Images containing Broken glass | 10 |
| Total Broken glass annotations | 103 |
| Images selected for manual review (4+ annotations) | 4 |

The most annotation-dense image contained 51 broken-glass polygon annotations. Other images contained 26, 14, and 5 annotations respectively.

### Fragment grouping experiment

For the 51-fragment example, the notebook:

1. Parses each polygon and extracts its normalized minimum/maximum coordinates.
2. Represents each fragment using its bounding rectangle.
3. Computes pairwise minimum gaps between fragment bounding boxes.
4. Applies agglomerative clustering using a precomputed distance matrix.
5. Uses complete linkage and a normalized distance threshold of `0.035`.
6. Builds one enclosing group box for each resulting cluster.

The saved experiment produced:

| Measure | Result |
|---|---:|
| Original fragment annotations | 51 |
| Generated spatial groups | 28 |
| Fragments accounted for | 51 |

All 51 input fragments were assigned to one of the 28 generated groups.

### Discussion

The grouping experiment demonstrates a possible way to consolidate nearby fragments into spatial clusters. It does **not** establish that 28 is the objectively correct number of broken-glass objects. The threshold is a heuristic, and the use of axis-aligned bounding-box gaps can merge fragments that are close in image space but belong to separate physical objects. Conversely, fragments of one object may remain separated if their bounding boxes are farther apart than the threshold.

The output should therefore be treated as an annotation-assistance proposal. Human review is required before replacing the original labels or using grouped labels as ground truth.

---

## Interactive Annotation and Verification

The annotation notebook contains a 59-class local/Colab-compatible annotation workflow and a corrected-label verification script.

### Implemented capabilities

- Read the class list from `data.yaml`.
- Load an image and its existing YOLO annotations.
- Display existing detection boxes.
- Draw multiple bounding boxes using mouse interaction.
- Assign a class ID through a class selector.
- Delete the most recently added box.
- Clear the current set of boxes.
- Save corrected annotations in YOLO detection format.
- Validate and render saved labels for visual inspection.

### YOLO detection label format

Each object is stored on a separate line:

```text
class_id x_center y_center width height
```

The four coordinates are normalized values in the range `[0, 1]`. The class ID is a zero-based integer matching the order in `data.yaml`.

### Verification checks

A correction should be reviewed for:

1. Correct class ID.
2. Coordinates within image bounds.
3. Positive box width and height.
4. Adequate coverage of the target object.
5. No accidental inclusion of unrelated objects.
6. Correct handling of multiple objects in the same image.
7. Agreement with the project's annotation policy.

The archive notebook contains early UI experiments with Gradio, ipycanvas, and HTML canvas. The current annotation workflow and verification logic are in notebook 04.

---

## Results

### Dataset audit

| Split | Images / labels | Instances |
|---|---:|---:|
| Train | 1,049 | 3,322 |
| Validation | 250 | 854 |
| Test | 200 | 606 |
| **Total** | **1,499** | **4,782** |

All reported images in the three splits have corresponding label files in the audit output.

### Annotation-policy distribution

| Policy | Classes | Share |
|---|---:|---:|
| INDIVIDUAL | 50 | 84.75% |
| REVIEW | 8 | 13.56% |
| GROUP | 1 | 1.69% |

### Polygon conversion

| Conversion check | Result |
|---|---:|
| Training label files processed | 1,049 |
| Detection label files created | 1,049 |
| Polygon annotations converted | 3,322 |
| Detection boxes created | 3,322 |
| Malformed annotations reported | 0 |

### Broken-glass analysis

| Measure | Result |
|---|---:|
| Training images containing Broken glass | 10 |
| Broken-glass polygon annotations | 103 |
| Highest fragments in one image | 51 |
| Images added to manual-review queue | 4 |
| Groups generated for 51-fragment example | 28 |

---

## Interpretation

### 1. Label coverage is complete for the audited splits, but completeness is not correctness

The audit found matching label-file counts for all 1,499 images across train, validation, and test. This is a useful integrity check: it reduces the risk of silently ignoring images because their label files are missing.

However, one-to-one image/label coverage does not prove that every object is annotated correctly. It does not detect missed objects, incorrect class assignments, loose boxes, or inconsistent annotation semantics. Visual verification and class-level audits remain necessary.

### 2. Polygon-to-box conversion is structurally lossless in instance count, not in geometry

The batch conversion produced 3,322 detection boxes from 3,322 polygon annotations, with zero malformed annotations reported in the saved run. This indicates that the parser successfully processed the audited training labels.

The conversion preserves class identity and object count but discards polygon geometry. It should therefore be considered a representation transformation, not a quality improvement by itself.

### 3. Broken glass exposes a semantic annotation problem

The 103 broken-glass annotations occur in only 10 training images, and one image alone contains 51 fragments. This is a highly concentrated annotation pattern. A detector trained to predict each fragment separately may learn a different task from a detector trained to identify a broken-glass litter event.

The correct policy depends on the intended application:

- If the goal is to localize every visible shard, individual fragment annotations may be appropriate.
- If the goal is to detect a broken-glass litter occurrence, grouping nearby fragments may better match the operational definition.
- If the goal is to segment the physical fragments, retaining polygon annotations is preferable to converting them to boxes.

The annotation policy must be selected based on the target task, not solely on convenience.

### 4. The grouping experiment is a heuristic, not ground truth

The reduction from 51 fragments to 28 spatial groups is an exploratory result. The clustering threshold (`0.035`) controls the grouping behaviour and may be sensitive to image scale, fragment density, and annotation quality. The experiment demonstrates a reproducible grouping mechanism but requires expert review and threshold validation before use in a final dataset.

### 5. Manual review is a targeted quality-control strategy

The review queue focuses on images with at least four broken-glass annotations. This concentrates inspection effort on cases where fragmented labels are most likely to create ambiguity. It does not imply that images with fewer fragments are necessarily correct; it is a prioritization rule rather than a complete quality guarantee.

---

## Setup and Execution

### Requirements

The repository's `requirements.txt` lists:

- NumPy
- pandas
- Matplotlib
- Pillow
- OpenCV
- PyYAML
- scikit-learn
- Gradio
- ipycanvas
- ipyevents
- ipywidgets

### 1. Clone the repository

```bash
git clone https://github.com/sudo-rm-abdullah/TrashNet-Waste-Detection.git
cd taco_waste_detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For Google Colab, install the requirements in a notebook cell if the runtime does not already provide them:

```python
%pip install -r requirements.txt
```

Some interactive widgets require the relevant Jupyter/Colab widget support to be enabled. The annotation notebook includes the Colab widget-manager setup used in the original experiments.

### 4. Configure the dataset path

The notebooks were originally developed with a Google Drive path similar to:

```python
from pathlib import Path

DATASET = Path(
    "/content/drive/MyDrive/AI Projects/Trash Detection/"
    "Dataset/TACO.v1-version-1.yolov11"
)
```

Update this path to the location of your own TACO YOLO export. The directory must contain `data.yaml` and the expected image/label split folders.

### 5. Run notebooks in order

Recommended execution order:

1. `01_dataset_audit_and_annotation_policy.ipynb`
2. `02_polygon_to_bbox_conversion_and_viz.ipynb`
3. `03_class_distribution_and_broken_glass_analysis.ipynb`
4. `04_annotation_tool_and_verification.ipynb`

`05_archive_ui_prototypes.ipynb` is retained for development reference and is not required for the main workflow.

---

## Output Artifacts

Depending on the notebook and configured dataset path, the workflow generates:

| Artifact | Description |
|---|---|
| `actual_annotation_audit.csv` | Per-split image, label, and instance audit |
| `annotation_policy.csv` | Class ID, class name, and proposed annotation strategy |
| `detection/labels/*.txt` | Converted YOLO detection labels |
| `detection_conversion_report.csv` | Batch conversion summary and malformed-label report |
| `manual_review/broken_glass/` | Images and source labels selected for targeted review |
| Corrected YOLO `.txt` labels | Manually revised detection annotations |
| Verification visualizations | Source images overlaid with corrected boxes |

Generated outputs are written relative to the dataset workspace configured in the notebooks. They are not necessarily committed to this repository.

---

## Limitations and Quality Considerations

1. **No detector training results:** The repository covers dataset engineering and annotation preparation. It does not report a trained model's mAP50, mAP50-95, precision, recall, or inference speed.
2. **Annotation policy is task-dependent:** `GROUP` for Broken glass is a project-specific proposal, not an official universal TACO convention.
3. **Bounding boxes lose shape detail:** Polygon-to-box conversion removes contour information and may introduce background within the box, especially for thin or irregular litter.
4. **Class imbalance:** The 59-class taxonomy has a long-tail distribution. A complete class count is useful, but robust training may require sampling, targeted collection, or carefully justified class consolidation.
5. **Small broken-glass sample:** Only 10 training images contain Broken glass in the audited output. The grouping experiment is based on a small subset and should not be generalized without more examples.
6. **Clustering threshold sensitivity:** The `0.035` normalized gap threshold is heuristic. Different image resolutions, object densities, and annotation conventions may require different thresholds.
7. **Manual verification remains necessary:** A parser can validate syntax and coordinate ranges but cannot determine whether a box semantically matches the intended object.
8. **Notebook paths are environment-specific:** Original notebooks contain Google Drive/Colab paths. These must be changed when running locally.
9. **Prototype history:** Notebook 05 contains earlier UI experiments. Not every prototype should be considered a production-ready annotation application.

---

## Next Steps

- Complete manual review of the four highest-density broken-glass images.
- Validate the grouping threshold against multiple images and independent annotator decisions.
- Add quantitative annotation-quality checks for boxes outside image bounds, zero-area boxes, duplicate boxes, and suspiciously large overlaps.
- Compare individual-fragment and grouped-event annotation policies on a clearly defined detection task.
- Add a class-distribution visualization and report rare-class thresholds in the audit output.
- Export a final dataset version with immutable source labels and a documented change log.
- Train a baseline YOLO detector only after annotation policy and label quality are finalized.
- Evaluate the trained model using mAP50, mAP50-95, per-class precision/recall, confusion analysis, and a held-out test set.
- Add a version-pinned environment file and automated tests for polygon conversion and YOLO label validation.

---

## References

- [TACO — Trash Annotations in Context](http://tacodataset.org/)
- [TACO dataset paper — Trash Annotations in Context for Litter Detection](https://arxiv.org/abs/2003.06975)
- [Ultralytics — Object Detection Dataset Format](https://docs.ultralytics.com/datasets/detect/)
- [Ultralytics — Segmentation Dataset Format](https://docs.ultralytics.com/datasets/segment/)
- [scikit-learn — Agglomerative Clustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html)
- [Gradio documentation](https://www.gradio.app/docs)
- [ipycanvas documentation](https://ipycanvas.readthedocs.io/)

## License

See the repository's `LICENSE` file if one is added. The TACO dataset is a separate third-party resource; consult its official terms and citation requirements before redistributing dataset images or annotations.
