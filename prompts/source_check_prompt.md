# Task: independent data extraction from primary sources (blind re-check)

You are re-checking a literature survey for a review article on machine learning for soft materials (hydrogels, emulsions/colloids). For each paper in your input file, read the PRIMARY SOURCE and extract the fields below yourself. You are deliberately NOT given the survey's current values, so do not guess what they are; report only what the paper says. Accuracy matters far more than coverage: a wrong value reported confidently is the worst outcome; "could not access" is an acceptable answer.

Input: the JSON file named in your instructions (list of papers: study label, citation as recorded, DOI, publisher title).
Output: write a JSON list (one object per paper, same order) to the output path named in your instructions, then reply with a 5-10 line summary (how many read in full text / abstract only / not accessible, and anything surprising).

## How to get the text
Try, in order: https://doi.org/<DOI> landing page; open-access full text (publisher OA, PubMed Central / Europe PMC full-text, arXiv / ChemRxiv / bioRxiv preprints of the same paper, institutional repositories, Semantic Scholar); supporting information. Europe PMC search API: https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:<doi>&format=json&resultType=core (and /<PMCID>/fullTextXML). arXiv listing via https://export.arxiv.org/api/query?search_query=... If only the abstract is reachable, extract what the abstract supports and mark the rest null. Never fill a field from memory or from a secondary description (review articles, news); if you use a preprint, say so and note that numbers may differ from the published version.

## Fields per paper (JSON keys)
- study: copy from input.
- access: "full text" | "preprint full text" | "abstract only" | "not accessible".
- source_urls: list of URLs actually read.
- same_paper: true/false - does the DOI resolve to the paper described by the recorded citation? If the DOI was a GUESS, find the right DOI. correct_doi: the DOI you believe is right.
- biblio: {first_author_surname, all_author_surnames (in order, as far as visible), title, journal, year_of_publication (the year of the volume/issue it appears in; also give online_year if different), volume, pages_or_article_number}.
- material_system: one line (e.g. "PVA/gelatin hydrogels", "CsPbX3 perovskite nanocrystals").
- predicted_or_designed: one line - what the model predicts or what is being designed (e.g. "critical micelle concentration from molecular structure").
- algorithms_all: every ML/optimisation algorithm the paper trains or uses.
- main_algorithm: the headline / best-performing / central one, in the paper's words.
- main_model_family: one of: "neural network (dense/MLP)", "convolutional NN", "graph NN", "recurrent NN", "tree ensemble (RF, XGBoost, GBT...)", "SVM / kernel", "linear / logistic", "Gaussian process / Bayesian optimisation", "genetic / evolutionary", "reinforcement learning", "generative (VAE, GAN, diffusion, language model that generates candidates)", "differentiable simulation", "pair-potential / relative-entropy optimisation", "other" (say what). family_quote: verbatim sentence supporting it.
- is_generative_model: true/false/null (a model that generates new candidates: VAE, GAN, diffusion, generative language model).
- is_inverse_design: true/false/null (the workflow goes from a target property/structure to a candidate material or process settings).
- is_closed_loop: true/false/null (the model chooses the next experiment or simulation, results are fed back, repeated: active learning / Bayesian optimisation campaign / self-driving lab).
- task_quote: verbatim sentence(s) supporting the three flags.
- training_data_origin: "experiment (own)" | "literature / database" | "simulation or theory" | "mixed" (explain) - where the data the model learns from come from. origin_quote: verbatim.
- self_driving_lab: true/false/null - true ONLY for an autonomous experimental platform that runs the closed loop (make, measure, decide) without a human carrying out steps, and that the paper describes as self-driving / autonomous / fully automated closed loop. Robotic or automated rigs where a human is in the loop, and purely computational loops, are false. sdl_quote: verbatim.
- dataset_size: the number of data points the main model was trained/fitted on, counting train + validation + test together. For an active-learning / optimisation campaign: the total number of experiments (or simulations) evaluated in the largest single campaign, including the initial set. If the paper has several datasets or models, give the largest single dataset used for one model and list the others in dataset_alternatives. Integer, or null if the paper gives no usable number.
- dataset_size_basis: "stated" (the paper states this number explicitly) | "derived" (you computed it from stated quantities - show the arithmetic) | "not determinable".
- dataset_quote: verbatim sentence(s) with the number(s), and where in the paper (section / table / figure caption).
- dataset_alternatives: other defensible counts with one-line explanations (e.g. "molecules 111 vs data points 488", "per-target 25 vs total 275").
- n_input_features: number of input features/descriptors of the main model if stated (integer or null), with features_quote.
- confidence: "high" | "medium" | "low" for the dataset_size, with a short reason.
- notes: anything else a careful editor should know (retraction, erratum, different paper under this DOI, ambiguity).

Quotes must be copied verbatim from the source you read; if you cannot quote it, set the field to null. Do not invent page numbers. Work through all papers; save the output file incrementally (rewrite the whole JSON list after every 2-3 papers) so partial work survives an interruption.
