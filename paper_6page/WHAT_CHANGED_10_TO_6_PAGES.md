# AsanaAI paper: 10 pages to 6 pages (references included)

Source of the 10-page version: `paper/asanaai_research_paper.pdf` (untouched, md5 df8ae488...).
New version: `paper_6page/asanaai_research_paper_6page.pdf` (6 pages, letter, IEEE conference class).
Rebuild: `pdflatex asanaai_research_paper.tex` three times in this folder.

## Unchanged
All headline results, all numbers in Tables I, II and III, the method, the protocol, the caveats, all 33 references (every one still cited), authorship, title, availability links. Typography rules kept: bold only for the best value in a table column, italics only for run-in headings and a term's first definition.

## Removed or condensed, with where the information still lives
1. Table of 11 related systems (old Table I): removed. The claims it supported (G1 to G6) remain in the Introduction with their citations.
2. Bar chart of frame-level accuracy (old Fig. 3a): removed; every value is in Table I.
3. Input-rate line chart (old Fig. 3c): removed; all five values are in the text.
4. Per-pose recall and precision chart (old Fig. 3b): removed; all eight recall/precision pairs are now in the text.
5. Block diagrams of the two networks (old Fig. 2): removed; layer sizes, head widths, dropout, channels and parameter counts are now in Sections III-C and III-E.
6. Screenshot figures (old Figs. 4 and 5, nine images): removed, with their photo credits.
7. Hidden-joint table (old Table V): now one sentence with the same six pairs of numbers.
8. On-phone table (old Table VII) and efficiency table (old Table VI): now sentences with the same numbers.
9. Discussion recap of G1 to G6 and the cost-efficiency paragraph: removed (they restated results). Section VI is now Limitations and Future Work.
10. Contributions list: removed (it restated the research questions).
11. Author block: one shared affiliation line instead of five blocks; supervisor designation kept.

## Individual facts no longer in the paper
- Transition/unknown precision 0.91 to 0.96 (all models).
- 158 transition windows called Warrior II.
- Validation-half result of the decision rule (79.3%, 20.1%, three poses); the untouched-half result is kept.
- Result of the less conservative transition-logit offset (81.9% overall, four poses).
- CLIFF time on a T4 GPU (18.7 ms) and the derived 2.8 degree gain; CLIFF 164 ms on CPU is kept.
- Refresh cadence of the flow check and speech (about 10 s).
- Spoken back-off message wording (now "an ease-out-and-reset message").
- Values in the old related-systems table (for example 8.1/10 acceptance, about 90% accuracy).
- DOIs removed from 7 references that already carry volume and pages (Yuan, Sathyapriya, Aggarwal, Heo, Ozsezer, Yan, Loper). All other references unchanged.
- Rewording that changes a hedge: "differences of one or two points may be within the seed-to-seed variation, which we did not measure" (the earlier text said they were smaller than a variation that was not measured).

## Verification done on the PDF
- Clean rebuild: 0 LaTeX errors, 0 undefined references or citations, 0 overfull boxes, 0 missing glyphs.
- Full text of the PDF read page by page; page images inspected; opened in Chrome's PDF viewer (reports 6 pages).
- Old vs new PDF number comparison: every numeric token missing from the new PDF is listed above (or is a chart axis tick, a DOI, a screenshot credit or a related-systems-table figure).
- All figures moved from charts into text were checked against the chart source coordinates.
