# Scope rubric and fit score

Every candidate study, whether the authors chose it or Claude's literature search found it,
was given a **fit score** from 1 to 5 for how well it fits the review's scope. Only studies
scoring 4 or 5 are in `dataset_sizes.csv`.

**Provenance.** The prompts that carried this rubric in July 2026 were not kept. The
criteria below are restated from the project notes made at the time. The score-level
descriptions are drawn from the rationales actually written during scoring, and the
examples quote those rationales word for word.

## Scope criteria

A study is in scope when all four hold:

1. **Genuine machine learning.** A model is trained or fitted to data. Response-surface
   methodology or design of experiments on its own does not count, and neither does a
   physical system that "learns" without a trained model.
2. **Aimed at material design or discovery.** The model does one of three things:
   - forward prediction: from composition or structure to a property;
   - inverse design: from a target property to a candidate material or process;
   - closed loop: the model chooses the next experiment or simulation.

   Image segmentation, automated measurement or classification with no link to design
   score low.
3. **An in-scope material.** A soft, preferably stimuli-responsive, material in one of the
   review's classes: hydrogels, or emulsions and colloids.
4. **Extractable numbers.** A dataset size, and at the time a number of input features,
   can be taken from the paper. Feature counts were later dropped from the figures.

## Score levels

| score | meaning | included? |
|:--:|---|:--:|
| 5 | Core in scope: meets all four criteria clearly. | yes |
| 4 | In scope with a caveat. Examples: data from simulation rather than experiment; the design target is a proxy (viscosity for printability, aggregation propensity for gelation); machine settings are optimised rather than the material; small or estimated dataset. | yes |
| 3 | Borderline: one criterion is only partly met. Examples: the material is outside the class; the method is barely ML; an evaluation or benchmarking study with a weak link to design. | no |
| 2 | Tangential: doubtful on a core criterion, such as whether the material is a hydrogel at all, or measurement-only. | no |
| 1 | Out of scope. Not given to any recorded candidate. | no |

Across all four material classes in the wider survey, 200 candidates were scored:
86 scored 5, 92 scored 4, 19 scored 3 and 3 scored 2. This repository covers only
hydrogels and emulsions and colloids. Of the studies kept, the authors then removed
those outside the applications shown in the figures and four with no training dataset,
leaving 77 (45 scoring 5, 32 scoring 4).

## Examples (rationales as written during scoring)

**5:** Ruberu 2021: "Core in-scope: genuine BO design/optimization of printability for
GelMA/HAMA gels with a real 177-sample dataset and clear print-fidelity scoring."

**5:** Moriarty 2023: "Core in-scope: genuine deep learning for surfactant CMC (a key
emulsion-formulation property) with uncertainty quantification."

**4:** Zheng 2024 (fracture ConvLSTM): "Deep-learning forward surrogate for hydrogel
fracture; strong ML but trained on simulated network fields rather than experimental
design data, so indirect to material design."

**4:** Shang 2025: "Clean tabular emulsion-stability ML with extractable N and features;
design link is formulation screening (clinical) rather than novel material discovery."

**3, excluded:** Shokrollahi 2022: "Genuine CNN forward mechanical prediction of a
composite hydrogel, but trained on FE-simulated images and a biomedical composite that is
not stimuli-responsive."

**3, excluded:** Magzymov 2025: "Borderline-to-strong: microemulsion phase behavior is in
scope, but it is an evaluation study with modest ML novelty."

**2, excluded:** Ryu 2025 (microneedle): "Weak/tangential: ML-driven microneedle geometry
design, but the material is likely a 3D-print resin/photopolymer rather than a true
hydrogel (unverified), so scope as a hydrogel study is doubtful."

## The rationale column

`fit_rationale` in `dataset_sizes.csv` is the rationale written for each study. It is
blank for the 23 studies chosen by the authors: they were scored afterwards against the
same rubric, but no rationale was written down.
