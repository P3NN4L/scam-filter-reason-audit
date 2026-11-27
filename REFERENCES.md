# References

Eight papers, numbered in the order the notebook and the README make use of them.
Authors, years and venues were checked against the papers.

## Judging an explanation

1. Fayyaz, M., Yin, F., Sun, J., & Peng, N. (2024). *Evaluating Human Alignment and Model Faithfulness of LLM Rationale.*
   arXiv:2407.00219. <https://arxiv.org/abs/2407.00219>
   The two-axis design: is a rationale *aligned* with what a person marked, and is it *faithful* to what the model used. The closest precedent for the protocol here.
2. Mariotti, E., Arias-Duart, A., Cafagna, M., Gatt, A., Garcia-Gasulla, D., & Alonso-Moral, J. M. (2024).
   *TextFocus: Assessing the Faithfulness of Feature Attribution Methods' Explanations in Natural Language Processing.*
   IEEE Access, 12. <https://doi.org/10.1109/ACCESS.2024.3408062>
   Attribution methods judged against a random baseline; several behave close to random. The model for the random-baseline comparison.
3. Agarwal, C., Tanneru, S. H., & Lakkaraju, H. (2024). *Faithfulness vs. Plausibility: On the (Un)Reliability of Explanations from Large Language Models.*
   arXiv:2402.04614. <https://arxiv.org/abs/2402.04614>
   Faithfulness (is it true to the model?) against plausibility (does it sound right?). An explanation can be plausible and still be wrong.

## Explanations in scam warnings

4. Kim, H., Kim, C., Shin, S., & Kang, J. (2026). *SCRIPTMIND: Crime Script Inference and Cognitive Evaluation for LLM-based Social Engineering Scam Detection System.*
   EACL 2026, Industry Track. arXiv:2601.13581. <https://arxiv.org/abs/2601.13581>
   Step-by-step explanations raise and sustain user suspicion in simulated phone scams: the reason an alert's evidence matters.

## Scam and spam detection

5. Chang, C.-W., Sarkar, S., Salemi, H., Kim, H., Mitra, S., Purohit, H., Zhang, F., Hong, M., Cho, J.-H., & Lu, C.-T. (2025).
   *Scam Shield: Multi-Model Voting and Fine-Tuned LLMs Against Adversarial Attacks.* arXiv:2511.01746.
   <https://arxiv.org/abs/2511.01746>
6. Chiuseni, D., Bahizire, A., Hama, S., & Ndibwile, J. D. (2026). *Adversarial Robustness in Smishing Detection: A Comparative Analysis of Adversarial Fragility in Classical vs. Transformer-Based Detection Systems.*
   arXiv:2608.12889. <https://arxiv.org/abs/2608.12889>
   How fragile smishing detectors are under adversarial input; the bypass in the notebook is one instance.
7. Salman, M., Ikram, M., Basta, N., & Kaafar, M. A. (2025). *SpaLLM-Guard: Pairing SMS Spam Detection Using Open-source and Commercial LLMs.*
   arXiv:2501.04985. <https://arxiv.org/abs/2501.04985>
8. An, H., Ng, C., Dulal, S. S., Kim, J., & Cho, J.-H. (2026). *Grounded but Misleading: Evaluating Semantic Alignment in AI-Generated Security Explanations.*
   arXiv:2602.05056. <https://arxiv.org/abs/2602.05056>
   The nearest prior work: "grounding illusion" effects when SHAP evidence feeds LLM-written security explanations, on English corpora.
