# DRAFT — NOT FROZEN — disclosure for the next freeze: a language feature for comparing two counts

This file is a draft for the owner. It applies to nothing until a later dated freeze adopts it, before any scored call on the new templates.

## Disclosure (proposed text)

In the first set (H1-H20), NeuroLang answers failed on three templates that compare two counts. Those results were known when this freeze was prepared. A language feature for comparing two counts may be added to the engine after that, and before any scored call on the new templates (H21-H40). We knew when deciding this that 5 of the 20 new templates compare two counts. The engine used for the new set is then the commit frozen in this protocol, feature included.

The first set's published numbers are not changed. They were obtained on the engine frozen for that set, and they are not rerun.

## What this limits

- For the 5 new templates that compare two counts, the NeuroLang result is not an independent test of the language as it stood when the first set was run. The language was extended in response to the first set's failures on this kind of question, knowing that the new set contains such questions.
- On those 5 templates, the new set can show whether the extended language lets the agent answer such questions. It cannot show how the language as first frozen would have done on new questions of that kind.
- A difference between the two sets on count comparisons mixes three effects: the new feature, the new templates, and the agent. It is not read as evidence about any one of them.
- The SQL and ProvSQL arms are not affected. Their engines and prompts do not change. The contrast between languages on those 5 templates therefore compares SQL with the extended NeuroLang.

## Proposed sensitivity reading (pre-specified)

- Every primary reading of the new set is also reported **without the 5 templates that compare two counts**: H27, H30, H31, H32 and H40, which are 30 of the 120 scored questions (6 per template).
- Both readings are reported side by side, per arm, per model and per run: all 20 templates, and the 15 others.
  - The reading on all 20 templates stays primary.
  - The reading without the 5 is a sensitivity reading. No verdict depends on it alone.
- If the two readings lead to different verdicts for the contrast between languages, this is stated as a limit of the result, in the same place as the primary verdict.
- The verdict rules and intervals are the frozen ones, applied to the 90 scored questions of the 15 other templates. The smaller sample gives wider intervals, and this is stated with the numbers.

## What the freeze would also state

- The engine commit, and that it includes the feature.
- The engine check on that commit, as in V4.
  - The 204 NeuroLang reference programs of H1-H20 and the 240 stored agent programs (172 of H1-H20, 68 of H21-H40), in both settings.
  - Once they exist, the NeuroLang reference programs of H21-H40, which are being written apart from guidance and prompts.
- Whether the guidance or the prompts mention the feature. If they do, the new guidance text goes through the leak check like the rest.
