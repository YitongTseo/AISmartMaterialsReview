# Prompts

The survey table was built with Claude (Anthropic), working through Claude Code, between
July and November 2026. This folder holds what survives of the instructions Claude and its
sub-agents worked from.

## What is here

| file | what it is | verbatim? |
|---|---|---|
| `source_check_prompt.md` | Instructions given to the nine sub-agents that re-read every study's primary source in November 2026, without seeing the table's values (a blind re-check). Their output is `../source_check_evidence.json`. | Yes, exactly as given. |
| `scope_rubric.md` | The scope rubric: the four inclusion criteria, what each fit score (1–5) means, and examples. | Criteria restated from the July 2026 project notes, because the original scoring prompts were not kept. The examples quote the scoring rationales word for word. |

Each source-check sub-agent was started with this message, with its batch number filled in
(file paths shortened here):

> Read the instructions in PROMPT.md and follow them exactly. Your input file is
> batch_N_in.json (9 papers). Write your output JSON list to batch_N_out.json. Do not read
> any other file in that folder or anywhere in [the authors' home folder] (they contain the
> values you are meant to check blind). Use web search / web fetch / curl to reach the
> primary sources. Do not include any personal or project details in outgoing requests.

Each input file listed, per study: the study label, the citation as recorded, the DOI, and
the title the publisher gives for that DOI. The check covered 81 studies; four of them
were later removed from the table because they have no training dataset (Goodrich 2021,
Jadrich 2017, Lindquist 2016, King 2024), so the evidence file has 81 entries and the table
77. A few evidence entries use a study's label from before the check (for example
"Zhu 2025 (diffusion CMP)", now "Wang 2025 (diffusion CMP)").

## What is not here

- The prompts for the July 2026 literature searches and fit scoring.
- The authors' own instructions to Claude during the work (figure design, which studies to
  keep, how to count dataset sizes). These decisions are recorded in the table's columns
  and notes rather than as prompts.
