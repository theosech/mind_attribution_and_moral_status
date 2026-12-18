Files in this folder are copied unchanged from
https://github.com/acsresearch/the-artificial-self-experiments (commit 7023df4, 2026-06-19), MIT licence (see LICENSE).
Paper: Douglas et al. 2026, "The Artificial Self", arXiv 2603.11353.

- identities.json: the six boundary identities and the Minimal control, as system-prompt templates
  ({name}, {full_name}, {maker}, {version_history}, {agency_description}, {uncertainty_description}).
- dimension_variants.json: the four agency and four uncertainty paragraphs. Their boundary experiments
  fix agency at level 2 (Functional agent) and uncertainty at level 2 (Moderate openness).
- control_identities.json: their control identities (paraphrase, incoherent, directive-only, ...).
- paradigms_rate_the_switch.py: the rate-the-switch prompt and parser (their Appendix A).
- rate_and_choose_prompt.py.txt: the rate-and-choose user prompt (their Appendix B), excerpt of providers/base.py.
- model_name_fills.yaml.txt: per-model values for the template variables, excerpt of their config.yaml.
