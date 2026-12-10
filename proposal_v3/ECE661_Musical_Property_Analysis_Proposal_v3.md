# When Does Multi-Task Learning Help Symbolic Music Tagging?

*Shared and Task-Specific Representations for Instrumentation and Genre/Style Prediction*

ECE661 Fall 2026 | Project Proposal | October 26, 2026

**Group:** 34
**Members:** Zhengyue Guo / Minxian Yan / Shaorong Xu

## 1. What are we trying to do?

We aim to build a system that predicts musical properties from symbolic scores (MIDI or MusicXML or maybe Score Picture). Our initial targets are **instrument families** and **genre/style tags**, each represented by score-level prediction scores. The system could help organize and search music collections with incomplete descriptive metadata. The final set of tags will depend on a preliminary audit of available annotations.

Our research question is **when sharing musical representations helps or hurts these two tagging tasks**. We will compare independent models, a fully shared model, and a shared model with task-specific pooling. We will also examine whether sharing is more useful when labels for one task are limited. This connects to ECE661 topics including Transformers, attention, representation learning, multi-task training, and generalization.

We discussed this direction with a TA on Zoom and received preliminary encouragement to explore it. We welcome feedback on the scope, feasibility, and expected workload of the proposed experiments.

## 2. How is it done today?

Symbolic music classification has been studied using hand-crafted musical statistics and learned sequence representations. MusicBERT [1] shows that pretrained symbolic-music Transformers can support genre and style classification. PDMX [2] provides MusicXML scores and associated metadata that may support our proposed tasks. Prior work on multi-task musical representation learning [3] also motivates investigating shared and specialized features; we do not claim to invent multi-task learning or attention pooling.

Our intended contribution is a **controlled empirical comparison** of representation-sharing strategies for symbolic score tagging, including their predictive performance, training cost, and behavior under limited label availability. We may reuse established parsing tools and model components rather than train a large foundation model from scratch. A compatible pretrained symbolic encoder is a possible additional baseline, subject to checking input compatibility and metadata leakage.

## 3. What is our approach, and why might it work?

**Data and input.** We will first audit PDMX for usable scores, licensing filters, label coverage, class balance, and overlap between the two tasks. We will select a manageable subset and define a supported tag vocabulary based on this audit. The model will consume musical content such as pitch, note onset, duration, and anonymous part structure, **not** titles, composer names, instrument identifiers, part names, or descriptive metadata that directly reveal target labels. MIDI and MusicXML are alternative symbolic formats; we do not require two separate input modalities. We will use work-grouped splits to reduce leakage across versions or segments of the same composition.

**Main comparisons.** We plan a lightweight, reproducible sequence-model pipeline, with architecture and training budget refined after pilot runs:

| Model | Purpose |
|---|---|
| **B0: Feature baseline** | Simple classifiers using musical statistics (e.g., pitch range, rhythm, polyphony). |
| **B1: Independent models** | Separate neural encoders for instrumentation and genre/style. |
| **B2: Shared model** | One shared encoder and pooled representation, with two task heads. |
| **B3: Task-specific pooling** | One shared encoder, with different attention-based aggregation for each task. |

The tasks may benefit from shared pitch, rhythmic, and structural patterns, while instrumentation may rely more on individual parts and genre/style on broader musical context. Task-specific pooling is intended to test this hypothesis, not assumed to be better. Both outputs are multi-label where supported by the annotations. We will handle class imbalance and missing task labels explicitly; absent annotations will not automatically be treated as confirmed negative labels.

**Fair comparison.** We will keep data splits, inputs, and evaluation procedures consistent, and report parameter counts and approximate training cost. We will prioritize checking whether any B3 advantage could be explained by additional model capacity; a lightweight parameter-matched control will be attempted if feasible.

## 4. What are the risks?

**Annotation quality.** PDMX may have sparse or inconsistent genre/style labels, and instrument identity is not always recoverable uniquely from notes alone. We will inspect label distributions and examples, retain well-supported categories, and merge categories only where musically justified. If a usable second task cannot be established, we will evaluate an alternative annotated dataset or discuss a revised task with the TA rather than invent ground-truth labels. We will distinguish missing annotations from verified negatives.

**Data leakage and generalization.** Explicit metadata can trivially reveal targets; related arrangements can also appear in multiple splits. We will remove target-revealing fields and group known related works before splitting, documenting remaining uncertainty. Joint training may improve one task but harm the other, so both tasks will be evaluated separately.

**Compute and scope.** Dataset access, preprocessing cost, and training runtime remain to be measured. Early pilot experiments will determine practical model size, sequence length, and subset size. We will prioritize a reliable two-task comparison over additional architectures or modalities.

## 5. How long will it take?

We plan approximately six weeks. **Weeks 1–2:** audit the dataset and labels, establish preprocessing and a leakage-aware split, and run B0 plus a small neural pilot. **Weeks 3–4:** implement and compare B1–B3. **Weeks 5–6:** complete the required label-efficiency extension, investigate errors and key tradeoffs, and prepare the demonstration, poster, and report. We may use the optional November 16 check-in for feedback. The in-person poster session is December 9, and the final report is due December 11. The plan may be adjusted after the dataset audit and TA feedback.

## 6. What are the final exams for success?

**Core deliverables.** A reproducible symbolic music tagging pipeline; a documented dataset subset and tag taxonomy; B0–B3 comparison tables; and error analysis. We will report macro average precision and macro/micro F1 for each task, with per-tag support. Model selection and thresholds will use validation data, not the test set.

**Required extension — label efficiency.** We will compare performance with several training-label budgets while holding validation and test sets fixed. In particular, we will examine whether supervision for one task helps when labels for the other task are limited. The exact fractions will depend on label support, and the available supervision will be documented so comparisons remain interpretable. This extension reuses the same dataset, models, and evaluation pipeline rather than introducing a separate prediction problem.

**Further exploration, if feasible.** We may analyze task interference (e.g., gradient similarity), run targeted ablations or repeated trials, compare with a compatible pretrained symbolic encoder, or examine sequence versus piano-roll representations. These are **not** required for the core result. Difficulty prediction and paired audio/symbolic modeling are outside the committed scope because they require additional labels or data alignment.

**Success criteria.** We aim for meaningful, reproducible comparisons against baselines and to identify whether, and under what conditions, sharing helps either task. Measurable gains in prediction or label efficiency would support the hypothesis; carefully documented neutral or negative results can also reveal limitations or negative transfer. We do not guarantee a numerical performance threshold. Final outputs will include code, results, a small score-tagging demonstration, a poster, and a written report.

## Team responsibilities

| Member | Primary area (tentative) |
|---|---|
| Shaorong + Minxian | Data preparation and preprocessing |
| Minxian + Zhengyue | Model development and training |
| Zhengyue + Shaorong | Evaluation and experimental analysis |

Each member will contribute technical work, collaborate on experiment design and interpretation, and participate in the poster, report, and Q&A. We will maintain approximately balanced workloads and may redistribute specific tasks as the project develops. Final individual contributions will be documented in the report.

## References

[1] Zeng et al. **MusicBERT: Symbolic Music Understanding with Large-Scale Pre-Training.** Findings of ACL-IJCNLP, 2021. https://aclanthology.org/2021.findings-acl.70/

[2] Long et al. **PDMX: A Large-Scale Public Domain MusicXML Dataset for Symbolic Music Processing.** ICASSP, 2025. https://github.com/pnlong/PDMX

[3] Li, S., & Sung, Y. (2025). Type-based mixture of experts and semi-supervised multi-task pre-training for symbolic music. *Expert Systems with Applications*, 292, 128613. https://doi.org/10.1016/j.eswa.2025.128613

## AI assistance disclosure (draft)

We use Generative AI tools to help identify relevant datasets, explore existing research and potential project directions, and assist in developing our research plan, experimental approach, and project timeline. All suggestions and references will be reviewed and verified by the team. No experimental results are claimed in this proposal.
