# Category shadows

Review snapshot: 2026-12-05 16:34 PST

See in_progress.html for observed test and training status; methods.html for motivation, controls, recipe, and limitations. Task IDs and results are preserved in results/review_summary.json.

The study extends known-teacher shadow training across four categories. Eight feasibility pilots ran, seven passed, and ToolBench failed on its longest input. Scope was reduced by user request to BBH, OMI2, IFEval, and Glaive. The microbatch sweep passed for representative microbatches 1/2/4, but longest examples fit only microbatch 1. Category-specific held-out attribution is not implemented or measured in these scripts.
