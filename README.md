# Machine learning for stimuli-responsive soft materials: a meta-dataset

This repository holds the meta-dataset, plotting code and figures behind Figures 2, 4 and 6
of the review *How can we use AI and machine learning to design stimuli-responsive
materials?* (in preparation). The table describes 77 published machine-learning studies
of **hydrogels** (36) and **emulsions and colloids** (41), from 2012 to 2026: what each
model is used for, what kind of model it is, and how much data it was trained on.

The table and the code were built with Claude (Anthropic), used through Claude Code. The
authors decided what to include and checked the results. See
[How the table was built](#how-the-table-was-built) and the [scope rubric](scope_rubric.md).

## Figures

Every figure is in [`figures/`](figures/) as PNG, PDF and SVG. Text in the PDF and SVG
files stays editable.

### Dataset size by model type

<img src="figures/dataset_size_by_model_type.png" width="760" alt="Ridgeline plot of dataset size for each model type">

All 77 studies. Each dot is one study at its dataset size. Each ridge is a kernel density
over log₁₀(dataset size) for one model type; its height scales with the square root of
the number of studies, and the tick marks the median. A dot's height within its ridge is
random and carries no meaning. Model types with fewer than three studies are shown as
dots only.

### Dataset size over time, by application

| Hydrogels (36 studies) | Emulsions and colloids (41 studies) |
|:--:|:--:|
| <img src="figures/dataset_size_by_application_hydrogels.png" width="420" alt="Dataset size over time for hydrogel studies, one panel per application"> | <img src="figures/dataset_size_by_application_emulsions_colloids.png" width="420" alt="Dataset size over time for emulsion and colloid studies, one panel per application"> |

One page per material class, one panel per application. Each study is a pictogram at its
publication year and dataset size (log scale).

- **Pictogram**: model type. **Colour**: research type (forward prediction, active
  learning, inverse design & generative).
- **Solid** pictogram: the paper states the dataset size. **Hatched**: it is derived
  from other quantities the paper gives.
- **Monitor badge**: trained on simulated data. **Robot-arm badge**: self-driving lab.
- A pictogram may sit up to about 0.9 years to the side of its year so that studies from
  the same year do not overlap. In the emulsions and colloids figure the years before
  2016 are on a compressed scale.

## Repository layout

```
dataset_sizes.csv              the meta-dataset: one row per study (drives all three figures)
source_check_evidence.json     the blind re-read of each primary source, with quotes
scope_rubric.md                inclusion criteria and what each fit score means
code/
  make_model_type_figure.py    → figures/dataset_size_by_model_type.*
  make_application_figures.py  → figures/dataset_size_by_application_<class>.*
  pictograms.py                pictograms, badges and label placement used by the above
  survey.py                    paths shared by the scripts
figures/
requirements.txt
```

## The table

`dataset_sizes.csv` has one row per study.

| column | meaning |
|---|---|
| `study` | First author and year, as printed on the figures. A qualifier in brackets separates studies that share an author and year. |
| `year` | Year of the journal volume the study appears in. |
| `material_class` | `Hydrogels` or `Emulsions/Colloids`. |
| `application` | What the model predicts or designs; sets the panel in the application figures. Four per class. |
| `research_type` | `Forward prediction`, `Active learning`, or `Inverse design & generative`; sets the colour in the application figures. |
| `model_type` | One of 12 model types; sets the row in the model-type figure. |
| `algorithm` | The specific algorithm (random forest, VAE, Bayesian optimisation, …). |
| `model_family` | One of 11 families; sets the pictogram in the application figures. A coarser grouping than `model_type`, made separately, so the two do not map one to one. |
| `dataset_size` | Number of data points the model was built on (N). |
| `dataset_size_estimated` | `no` if the paper states N; `yes` if N is derived from other stated quantities. |
| `dataset_size_low`, `dataset_size_high` | Range the source supports, where N is uncertain. |
| `dataset_size_note` | How N was counted, where it needed a choice. |
| `feature_dim`, `feature_dim_estimated` | Number of input features per data point. Recorded during the survey; not used in these figures. |
| `simulated_data` | `yes` if the training data come from simulation or theory, not experiment. |
| `self_driving_lab` | `yes` for an autonomous platform that runs the make–measure–decide loop without a person carrying out steps. |
| `source_check` | `confirmed` if the source check found the recorded values right; `corrected` if one or more were changed to match the source. |
| `in_scope` | `yes` for every row (see the fit score). |
| `how_found` | `chosen by the authors` (23 studies) or `found by Claude literature search` (54). |
| `fit_score` | Fit to the review's scope, 1–5; only studies scoring 4 or 5 are included. See [`scope_rubric.md`](scope_rubric.md). |
| `fit_rationale` | One-line reason for the score. Blank for studies chosen by the authors. |
| `citation` | Full reference, checked against Crossref. |

### How dataset size is counted

- For a trained model, N is the number of data points, counting training, validation and
  test sets together.
- For active learning, Bayesian optimisation and self-driving labs, N is the number of
  experiments (or simulations) run, including the initial set.
- For evolutionary, reinforcement-learning and simulation-in-the-loop work, N is the
  number of candidates, episodes or iterations evaluated.
- Where a study has several models or campaigns, N is the study total.

These are not the same kind of quantity, so compare studies within a research type with
more confidence than across research types.

## How the table was built

1. **Selection.** The authors chose 23 studies. Claude's literature-search agents found
   candidates for each material class and gave every candidate, and the authors' 23, a
   fit score from 1 to 5 against the review's scope rubric (`scope_rubric.md`). Studies
   scoring 4 or 5 were kept. The authors then removed studies outside the applications
   shown in the figures.
2. **Labelling.** Claude recorded application, research type, model type, dataset size
   and the other columns from each paper.
3. **Source check.** In November 2026 Claude sub-agents re-read every study's primary
   source without seeing the recorded values. Their findings, with verbatim quotes and the URLs
   read, are in `source_check_evidence.json`. 58 sources were read in full text, 14 as a
   preprint or accepted manuscript, 8 as abstract only, and 1 could not be reached.
   Where the source clearly supported a different value, Claude corrected the table;
   where the choice was a matter of judgement (for example how to count a study with
   several campaigns), the authors decided.
   Four studies were removed at this step because they have no training dataset; they
   remain in the evidence file, which therefore has 81 entries.

Quotes in the evidence file were gathered by an AI model. Go to the paper before relying
on any single value.

## Reproducing the figures

Python 3.11 or later.

```bash
pip install -r requirements.txt
python code/make_model_type_figure.py
python code/make_application_figures.py
```

Both scripts read `dataset_sizes.csv` and write into `figures/`, from whatever directory
they are run. To change a figure, edit the table and run the script again.

`make_application_figures.py` places pictograms and labels automatically and prints a
check for each page: label clashes and icon clashes (both should be 0). Placement is
deterministic, so the same table gives the same figure. The figures use Arial, falling
back to Helvetica, then DejaVu Sans; with a different font the label positions shift, so
check the printed clash counts. The figures here were made with matplotlib 3.10.8 on
macOS.

## Limitations

- The survey is not exhaustive. It is a sample of studies the authors and the search
  judged relevant to stimuli-responsive material design.
- Application categories were proposed by Claude; several studies could fit more than
  one.
- 24 dataset sizes are derived rather than stated in the paper.

## Licence

MIT (see [`LICENSE`](LICENSE)). It covers the code, the table, the figures and the
rubric. The quotes in `source_check_evidence.json` are short excerpts from the cited
papers and remain their publishers' copyright.
