---
title: 'AI Foundation Models for Functional MRI: A Systematic Review of Model Design, Training Strategies, and Clinical Applications'
authors: 'Katayoun Niki Maleki, Marzieh Zare, Aref Pariz, Krishnendu Vyas, Anujit Saha, Connor Dalby, Austin Dibble, Arkajyoti Mitra, Md Imtiaz Hossain, Michele Svanera, Binu P Thomas, Albert Montillo, Hamed Ekhtiari'
year: 2025
---

# AI Foundation Models for Functional MRI: A Systematic Review of Model Design, Training Strategies, and Clinical Applications

**Authors:** Katayoun Niki Maleki, Marzieh Zare, Aref Pariz, Krishnendu Vyas, Anujit Saha, Connor Dalby, Austin Dibble, Arkajyoti Mitra, Md Imtiaz Hossain, Michele Svanera, Binu P Thomas, Albert Montillo, Hamed Ekhtiari

## Abstract

Objective: Foundation models are designed to learn generalizable representations from large-scale data for downstream applications using artificial intelligence (AI) tools. Models using functional magnetic resonance imaging (fMRI) during pretraining vary widely in architecture, pretraining data, evaluation and application, which makes comparison difficult. This review systematically identifies and characterizes fMRI foundation models, synthesizes their pretraining characteristics, design choices, adaptation methods and downstream applications, and examines gaps in reported evaluations of generalization and sample-efficient transfer, as well as limitations in comparisons across models.

Approach: We searched PubMed, arXiv, bioRxiv, OpenReview and Google Scholar through 30 June 2026for reports introducing a model the authors explicitly termed a foundation model and that used fMRI data during pretraining. We extracted pretraining data, architecture, learning paradigm and objective, adaptation, zero-shot and few-shot evaluation, and downstream applications, grouped into three non-clinical and five clinical categories.for reports introducing a model the authors explicitly termed a foundation model and that used fMRI data during pretraining. We extracted pretraining data, architecture, learning paradigm and objective, adaptation, zero-shot and few-shot evaluation, and downstream applications, grouped into three non-clinical and five clinical categories.

Main results: Thirty-seven models were included. Resting-state fMRI alone was used in 19 models (51.4%), resting-state with task fMRI in 17 (45.9%) and task fMRI alone in one (2.7%). fMRI was the only neuroimaging modality in 30 models (81.1%); seven combined fMRI with other neuroimaging modalities. Transformer components were reported in 29 models (78.4%) and self-supervised learning was the primary paradigm in 28 (75.7%); masked autoencoding was the most frequently retained objective label, in nine (24.3%). Finetuning was reported for 30 models (81.1%); zero-shot evaluation for 14 (37.8%) and few-shot for seven (18.9%), with neither explicitly reported for 19 (51.4%). Non-clinical applications were reported for 31 models (83.8%) and clinical applications for 27 (73.0%), with 21 (56.8%) in both, giving 73 model-to-category assignments. The most frequently reported downstream application categories were brainbehavior/demographics associations (25), disease/disorder diagnosis (24) and brain activity and state decoding (13). Code repositories were identified for 24 models (64.9%).

Significance: The proliferation of fMRI foundation models has outpaced evaluation of the capabilities that make foundation models useful, particularly generalization and sample-efficient transfer. Pretraining is concentrated in a few dataset families, zero-and few-shot evaluations remain limited, and downstream applications focus primarily on two categories: "brain-behavior/demographics associations" and "diagnostic biomarker" tasks. Reported coverage is broad and does not establish generalization or clinical utility, and reporting variation limits direct comparison. Comparisons against strong task-specific baselines on held-out datasets and clinical populations, using standardized splits and varying amounts of labeled data, would establish whether these models deliver generalizable benefits.

## Article

### Introduction

Functional magnetic resonance imaging (fMRI) measures blood-oxygen-level-dependent (BOLD) signals, an indirect marker of neural activity, across cognitive and behavioral states (1,2). Resting-state fMRI characterizes spontaneous activity and functional connectivity in the absence of an explicit task . Resting-state fMRI characterizes spontaneous activity and functional connectivity in the absence of an explicit task (3)..

Its high dimensionality, interdependent spatial and temporal structure, and noise make analysis challenging (4). Task-specific models may not generalize across datasets, populations, and applications, motivating reusable representations that transfer across experimental settings . Task-specific models may not generalize across datasets, populations, and applications, motivating reusable representations that transfer across experimental settings (5)..

Deep learning learns multilevel representations directly from data through successive nonlinear transformations, rather than relying solely on engineered features (6,7). In neuroimaging, these representations can capture complex nonlinear relationships and task-relevant patterns . In neuroimaging, these representations can capture complex nonlinear relationships and task-relevant patterns (8)..

Foundation models extend this approach through broad pretraining followed by adaptation to diverse downstream tasks (6). BrainLM is an early fMRI example . BrainLM is an early fMRI example (9); subsequent models use fMRI alone or with structural MRI (sMRI), diffusion MRI (dMRI), electroencephalography (EEG), or magnetoencephalography (MEG) ; subsequent models use fMRI alone or with structural MRI (sMRI), diffusion MRI (dMRI), electroencephalography (EEG), or magnetoencephalography (MEG) (10)(11)(12)(13)(14). Figure . Figure 1 contrasts this reusable-pretraining paradigm with task-specific modeling. contrasts this reusable-pretraining paradigm with task-specific modeling.

We systematically review models that used fMRI during pretraining, including multimodal models, with each distinct model entry as the unit of analysis. We synthesize pretraining data, architecture, learning paradigms and objectives, adaptation, code availability, zero-and few-shot evaluation, and downstream applications.

Previous reviews addressed foundation models across brain imaging modalities (15), large-scale AI in neuroscience , large-scale AI in neuroscience (16), non-invasive brain decoding , non-invasive brain decoding (17), and Transformers for fMRI , and Transformers for fMRI (18). To our knowledge, this is the first systematic review dedicated to fMRI foundation models. It adds an explicit per-model classification of non-clinical and clinical applications, informed where applicable by the FDA-NIH BEST framework . To our knowledge, this is the first systematic review dedicated to fMRI foundation models. It adds an explicit per-model classification of non-clinical and clinical applications, informed where applicable by the FDA-NIH BEST framework (19), and preserves source units and derivations for pretraining scale. Unique participants are reported when available; percentages are used to derive pretraining counts only when the source provides the necessary allocation. Otherwise, the source total and its unit are retained. We examine reporting of generalization and sample-efficient transfer, as well as the balance between resting-state and task fMRI. ), typically with objectives that differ from the downstream tasks, to learn reusable representations that can be adapted to new participants, datasets, and applications. The schematic is conceptual and shows fMRI as a pretraining input, sometimes alongside other modalities; models that predict fMRI from stimulus representations are discussed separately., and preserves source units and derivations for pretraining scale. Unique participants are reported when available; percentages are used to derive pretraining counts only when the source provides the necessary allocation. Otherwise, the source total and its unit are retained. We examine reporting of generalization and sample-efficient transfer, as well as the balance between resting-state and task fMRI. ), typically with objectives that differ from the downstream tasks, to learn reusable representations that can be adapted to new participants, datasets, and applications. The schematic is conceptual and shows fMRI as a pretraining input, sometimes alongside other modalities; models that predict fMRI from stimulus representations are discussed separately.

The review covers models identified through June 30, 2026, and aims to clarify reporting and evaluation needs rather than rank performance.

### Methods

This systematic review characterized models that used fMRI during pretraining. We extracted model dates, pretraining data and modalities, architectures, learning paradigms and objectives, fine-tuning, zero-and few-shot evaluation, and downstream applications.

### Protocol and registration

The review was registered in PROSPERO (CRD420261493337; [https://www.crd.york.ac.uk/prospero/view/CRD420261493337](https://www.crd.york.ac.uk/prospero/view/CRD420261493337)), with the final search on 30 June 2026.), with the final search on 30 June 2026.

Two aspects differed from the registration: Google Scholar screening stopped after 309 results without a prespecified stopping rule, and distinct model entries, rather than models not previously reported, formed the unit of inclusion, with reports and versions linked to one entry.

### Search Strategy

Following PRISMA 2020 (20), we searched PubMed, arXiv, bioRxiv, OpenReview, and Google Scholar on June 30, 2026, without date restrictions, using foundation-model terms ("foundation model(s)"

and "foundational model(s)") and fMRI terms ("fMRI," "functional MRI," and "functional magnetic resonance imaging"). Supplementary Table S2 gives platform-specific syntax. Preprint platforms were included because some models were unavailable in journals. We screened the first 309 Google Scholar results in returned order, stopping when results were judged no longer relevant. After deduplication, 11 further reports or versions of included models identified during screening were also counted as duplicates. Two authors (KNM and MZ) screened titles and abstracts, then reviewed potentially eligible or uncertain records in full text. Each exclusion received one primary reason, even when several applied. gives platform-specific syntax. Preprint platforms were included because some models were unavailable in journals. We screened the first 309 Google Scholar results in returned order, stopping when results were judged no longer relevant. After deduplication, 11 further reports or versions of included models identified during screening were also counted as duplicates. Two authors (KNM and MZ) screened titles and abstracts, then reviewed potentially eligible or uncertain records in full text. Each exclusion received one primary reason, even when several applied.

SCMA was excluded because only its abstract was accessible. Figure 2 summarizes selection. summarizes selection.

### Eligibility criteria

Inclusion criteria: Reports introduced a distinct model explicitly described by its authors as a "foundation model" and used fMRI during pretraining. Both fMRI-only and multimodal neuroimaging models were eligible, including models using fMRI as an input or training target. Preprints were eligible.

Multiple reports or versions of one underlying model were linked and counted once. Papers merely proposing that a model could become a foundation model were excluded.

Exclusion criteria: We excluded models not explicitly identified as foundation models; models using fMRI only for evaluation, validation, or downstream tasks rather than pretraining; and reports without an accessible full-text English version.

### Data Extraction

Authors extracted data into predefined model-level fields. Data extraction was performed independently by two reviewers (KNM and MZ). Discrepancies and conflicts were discussed and resolved by a third reviewer (HE). Extraction used the article version linked in Supplementary Table S5 and its tables, figures, captions, appendices, supplements, and official repository when available; alternative manuscript versions were not used. Unidentified information was recorded as "Not reported," which denotes unavailable reporting rather than demonstrated absence. and its tables, figures, captions, appendices, supplements, and official repository when available; alternative manuscript versions were not used. Unidentified information was recorded as "Not reported," which denotes unavailable reporting rather than demonstrated absence.

Reports of one underlying model were linked to a single entry. Temporal analysis used the earliest modelrelated date identified: preprint submission date or, for journal articles, received date when available.

These heterogeneous events do not establish a common date of public availability.

A secondary extraction (Supplementary Table S4) recorded input representation, atlas, repetition time (TR), sites or cohorts, preprocessing, harmonization, pretraining loss, adaptation, and downstream metrics. Values and source locations were extracted. Preprints replaced linked versions for BrainMass, fMRI-LM, NeuroSTORM, and MV-BrainFM; seven models could be read only from abstracts or repositories.) recorded input representation, atlas, repetition time (TR), sites or cohorts, preprocessing, harmonization, pretraining loss, adaptation, and downstream metrics. Values and source locations were extracted. Preprints replaced linked versions for BrainMass, fMRI-LM, NeuroSTORM, and MV-BrainFM; seven models could be read only from abstracts or repositories.

### Model characteristic categorization

Architectures were grouped as Transformer-based, Graph Neural Network (GNN)-based, Mambabased, Convolutional Neural Network (CNN)-based, or Other. Transformers had seven subgroups: Standard/Sequence, Vision, Graph, Diffusion, Mixture-of-Experts, Distance-Biased, and Multicomponent Transformer/LLM. Families were not mutually exclusive, except Graph Transformers were counted only as Transformers; GNNs required graph or hypergraph convolution without a Transformer backbone. One primary learning paradigm was assigned per model. Source objective terminology was retained and only identical labels combined, so counts do not represent distinct underlying objective families. Fine-tuning recorded whether any downstream evaluation updated pretrained parameters, not the proportion using it. Zero-and few-shot labels preserved source terminology for evaluation with no or limited task-specific training data. Missing information was "Not reported"; explicit adaptation without finetuning was distinguished from missing reporting. 2.6. Downstream task categorization Downstream tasks retained source terminology before grouping by purpose into three non-clinical and five clinical categories: brain-data generation, reconstruction, and forecasting (C1); brain activity and state decoding (C2); brain-behavior/demographics associations (C3); and diagnostic (C4), severity (C5), susceptibility/risk (C6), prognostic (C7), and predictive (C8) biomarkers. Clinical definitions used FDA-NIH BEST where applicable (19). Each model was counted once per category regardless of task count. The non-clinical categories were defined as follows: I. Brain data generation, reconstruction, and forecasting (C1): The output was brain-derived data, including generated or forecast fMRI/BOLD signals, reconstructed functional connectivity or connectomes, and generated or enhanced brain images. Such operations counted as downstream tasks only when evaluated on held-out data or targets, not when used solely as pretraining objectives. II. Brain activity and state decoding (C2): Tasks decoded stimulus-related information or cognitive, task, mental, or emotional states from brain activity. Labels varying within a participant across time or condition belonged here; participant-level characteristics constant within a session belonged to C3.

III. Brain-behavior/demographics associations (C3): Tasks examined or predicted demographic, biological, cognitive, or behavioral phenotypes, or subject identity. Tasks with a stated clinical role were assigned only to the relevant clinical category.

Clinical categories described the task's intended role rather than generic labels such as "classification"

or "prediction." Diagnostic (C4), susceptibility/risk (C6), prognostic (C7), and predictive (C8) definitions followed FDA-NIH BEST (19); severity (C5) separately covered current symptom burden, which BEST does not define as a distinct category. Assignment considered baseline condition, whether the endpoint was current or future, and whether response to a specified intervention was involved. Each task received one category, although a model could contribute to several. Classification of purpose does not establish a validated clinical biomarker.; severity (C5) separately covered current symptom burden, which BEST does not define as a distinct category. Assignment considered baseline condition, whether the endpoint was current or future, and whether response to a specified intervention was involved. Each task received one category, although a model could contribute to several. Classification of purpose does not establish a validated clinical biomarker.

IV. Diagnostic biomarker (C4): Tasks detected or confirmed a condition present at assessment, including case-control classification, differential diagnosis, and current subtype classification, even when termed "prediction." Current symptom burden without determining disease presence was C5; future onset or course was C6 or C7 according to baseline status.

V. Severity biomarker (C5): Tasks estimated current severity, stage, or symptom burden, including continuous scores, ordinal levels, and clinically defined grades measured near imaging.

Discretized severity remained C5; disease presence was C4 and subsequent change was C7.

### VI.

Susceptibility/risk biomarker (C6): Tasks estimated future onset of a condition not clinically apparent at baseline. Assignment required a future endpoint and baseline clinical status; "risk" or "prediction" alone was insufficient. Progression of established disease was C7.

### VII.

Prognostic biomarker (C7): Tasks estimated progression, recurrence, deterioration, remission, or recovery in established disease. Conversion to Alzheimer's disease from mild cognitive impairment was prognostic; contemporaneous diagnosis or amyloid status was diagnostic. Unlike C8, prognosis did not concern selection among treatments.

### VIII.

Predictive biomarker (C8): Tasks identified likely benefit, non-response, or harm from a specified treatment. Treatment-response stratification had to be the stated purpose; outcome forecasting in a treated cohort alone was insufficient. A treatment-by-marker interaction is stronger evidence of effect modification but was not required because coding reflected the reported intended role.

Thus, C8 assignment does not establish validated treatment-effect prediction.

### Results

### Study selection

The search identified 415 records: 50 arXiv, five bioRxiv, 16 PubMed, 35 OpenReview, and 309

Google Scholar. Removing 108 duplicates (97 before screening and 11 linked reports or versions found during screening) left 307 records. Title/abstract screening excluded 264 (R1 94, R2 21, R3 89, R4 60), and full-text assessment excluded six (R1 4, R2 1, R5 1), leaving 37 distinct models (Figure 2). Reason codes were R1, not described as a foundation model; R2, fMRI not used during pretraining; R3, no fMRI data; R4, not a primary model report; and R5, full text unavailable. Callouts mark selected design characteristics; "first" means the earliest instance among the included studies, not a claim of priority across the literature.). Reason codes were R1, not described as a foundation model; R2, fMRI not used during pretraining; R3, no fMRI data; R4, not a primary model report; and R5, full text unavailable. Callouts mark selected design characteristics; "first" means the earliest instance among the included studies, not a claim of priority across the literature.

### Pretraining data scale and composition

Pretraining scale varied in both recorded size and number of sources (Figure 4). Sources counted participants, acquisitions, recordings, sequences, or modality-specific cohorts, and some totals were derived from dataset-level values. Multimodal totals do not establish the number contributing fMRI.). Sources counted participants, acquisitions, recordings, sequences, or modality-specific cohorts, and some totals were derived from dataset-level values. Multimodal totals do not establish the number contributing fMRI.

Values therefore retain their source units and qualifications rather than representing harmonized unique fMRI participants.

### Pretraining datasets

Pretraining repeatedly used a small set of dataset families (Figure 5). HCP (51), UK Biobank (52), ABCD (53), and ABIDE (54) each appeared in approximately 30% or more of models. Disease-and condition-focused collections included ABIDE, ADNI (55), and PPMI (56); most other families appeared in fewer models.). HCP (51), UK Biobank (52), ABCD (53), and ABIDE (54) each appeared in approximately 30% or more of models. Disease-and condition-focused collections included ABIDE, ADNI (55), and PPMI (56); most other families appeared in fewer models.

Nineteen models (51.4%) used resting-state fMRI alone, 17 (45.9%) used resting-state and task fMRI, and one (2.7%) used task fMRI alone; thus 36 were assigned to categories containing resting-state data.

For FM-APP (10), MV-BrainFM (47), GTBFM (29), and MLGSL (32), acquisition context followed dataset descriptions because the reports described pretraining data only as fMRI. An unspecified acquisition category does not establish absence of resting-state data. S1). The inset shows resting-state, mixed resting-state/task, and task-only models.). The inset shows resting-state, mixed resting-state/task, and task-only models.

### Input types and preprocessing

Supplementary Table S4 records input representation, acquisition, and preprocessing. Twenty-one models used an atlas or parcellation, one an ICA network template (GTBFM (29)), six voxel-level or volumetric input, three cortical-surface or flattened maps, and six did not report representation. Five models used the 400-region Schaefer atlas with 50 Tian subcortical regions records input representation, acquisition, and preprocessing. Twenty-one models used an atlas or parcellation, one an ICA network template (GTBFM (29)), six voxel-level or volumetric input, three cortical-surface or flattened maps, and six did not report representation. Five models used the 400-region Schaefer atlas with 50 Tian subcortical regions (12,26,28,35,42). MV-BrainFM and BrainGFM used six and eight parcellations, respectively . MV-BrainFM and BrainGFM used six and eight parcellations, respectively (31,47). Voxel-level models were SLIM-Brain, NeuroSTORM, Omni-fMRI, NeuroMamba, SwiFT V2, and GenBrain . Voxel-level models were SLIM-Brain, NeuroSTORM, Omni-fMRI, NeuroMamba, SwiFT V2, and GenBrain (5,33,38,(44)(45)(46)..

Pretraining TR was reported for 14 models and not for 23; native values ranged from 0.46 to 3.0 s in Brain-OF (14). Seven models resampled to a common TR: 0.72 s in SLIM-Brain, Omni-fMRI, and Brain-DiT (45,46,49), 0.8 s in NeuroSTORM (5), 1 s in CortexMAE and TRIBE v2 (39,50), and 2 s in fMRI-LM . Seven models resampled to a common TR: 0.72 s in SLIM-Brain, Omni-fMRI, and Brain-DiT (45,46,49), 0.8 s in NeuroSTORM (5), 1 s in CortexMAE and TRIBE v2 (39,50), and 2 s in fMRI-LM (42). Brain-Semantoks downsampled to 2 s (43), whereas Brain Harmony handled TR heterogeneity within the model . Brain-Semantoks downsampled to 2 s (43), whereas Brain Harmony handled TR heterogeneity within the model (13)..

Harmonization was rarely addressed: fMRI-LM applied site-wise variance normalization (42), six models explicitly applied none (14,28,36,43,48,50), and 30 did not report it. PI-FC withheld ComBat to avoid leakage (36). Uneven reporting of acquisition, preprocessing, and harmonization prevents direct comparison on these properties.. Uneven reporting of acquisition, preprocessing, and harmonization prevents direct comparison on these properties.

### Pretraining objectives

Masked autoencoding reconstructs hidden time points, regions, or patches (57). Contrastive learning aligns views of the same sample while separating different samples (58). Joint-embedding predictive architectures (JEPA) predict hidden latent representations from visible context . Joint-embedding predictive architectures (JEPA) predict hidden latent representations from visible context (59). Autoregressive and forecasting objectives predict later time points or tokens from earlier ones.. Autoregressive and forecasting objectives predict later time points or tokens from earlier ones.

Self-supervised learning (60) was the primary paradigm for 28 models (75.7%), hybrid learning for five (13.5%), and supervised and unsupervised learning for two each (5.4%) (Figure 6). Thus 33 used selfsupervision primarily or within a hybrid approach. Masked autoencoding was the most frequent retained objective label (nine models; 24.3%), but related objectives may carry different labels. Requiring unlabeled data during pretraining, alone or with labeled data, would exclude the exclusively supervised Large Connectome Model ). Thus 33 used selfsupervision primarily or within a hybrid approach. Masked autoencoding was the most frequent retained objective label (nine models; 24.3%), but related objectives may carry different labels. Requiring unlabeled data during pretraining, alone or with labeled data, would exclude the exclusively supervised Large Connectome Model (40) and TRIBE v2 (50), reducing the inventory from 37 to 35 models. and TRIBE v2 (50), reducing the inventory from 37 to 35 models.

### Models grouped by pretraining objective family

Grouping the retained objective labels by the learning target they name gives overlapping families, because several models combine objectives (Supplementary Table S3). Masked modeling was named in 16 models, nine of them under the label masked autoencoding: BrainLM (9), BDO ). Masked modeling was named in 16 models, nine of them under the label masked autoencoding: BrainLM (9), BDO (28), NeuroSTORM , NeuroSTORM

### Model architecture

Transformers model token dependencies through self-attention (61); Mamba uses selective statespace layers with linear sequence-length scaling (62); CNNs apply locally shared filters across space or time (7)..

Twenty-nine models incorporated a Transformer as the main backbone or major component (Figure 7), four used GNNs, and two used Mamba. CNNs appeared as the primary backbone in one model and within BrainSymphony's multi-backbone design (12). MnemoDyn's wavelet-parameterized operator formed the separate Other category ), four used GNNs, and two used Mamba. CNNs appeared as the primary backbone in one model and within BrainSymphony's multi-backbone design (12). MnemoDyn's wavelet-parameterized operator formed the separate Other category (35). Families were not mutually exclusive. Architectures encoded spatiotemporal structure in different ways: hierarchical windowed attention in SwiFT V2 (33), Shifted Window Mamba and Mamba2 in NeuroSTORM and NeuroMamba (5,38), anatomical-distance-biased attention in MV-BrainFM (47), and graph-Transformer modeling with atlas handling in BrainGFM (31).. Families were not mutually exclusive. Architectures encoded spatiotemporal structure in different ways: hierarchical windowed attention in SwiFT V2 (33), Shifted Window Mamba and Mamba2 in NeuroSTORM and NeuroMamba (5,38), anatomical-distance-biased attention in MV-BrainFM (47), and graph-Transformer modeling with atlas handling in BrainGFM (31).

Graph-based models encoded regional relationships through spatiotemporal graph convolution (MeTSK Training frameworks included state-invariant contrastive learning in PI-FC (36), task-associated experts in BrainMoE , task-associated experts in BrainMoE (34), shared and routed multimodal experts in Brain-OF (14), state-space modeling with stochastic optimal control in BDO , shared and routed multimodal experts in Brain-OF (14), state-space modeling with stochastic optimal control in BDO (28), and patient-specific adaptation in FVB , and patient-specific adaptation in FVB (48)..

Similar backbones served different roles. GenBrain modeled multimodal three-dimensional images with a Diffusion Transformer, whereas Brain-DiT modeled ROI time series using metadata-conditioned diffusion (44,49). TRIBE v2 mapped audiovisual and language stimuli to BOLD responses, making fMRI the training target rather than the Transformer input (50).. TRIBE v2 mapped audiovisual and language stimuli to BOLD responses, making fMRI the training target rather than the Transformer input (50).

### Adaptation strategies

Fine-tuning updates some or all pretrained parameters using task-specific data (6) and was reported for 30 models (81.1%). Six did not fine-tune: five used frozen encoders with probes or decoders (21)(22)(23)35,39), and FM-APP generated regressor parameters instead , and FM-APP generated regressor parameters instead (10). Fine-tuning information was not recorded for BFM . Fine-tuning information was not recorded for BFM (11)..

### Fine-tuning approaches

Adaptation protocols varied (Supplementary Table S4). Eight models compared full fine-tuning with frozen-encoder probing ). Eight models compared full fine-tuning with frozen-encoder probing (12,13,26,28,38,43,45,46), and five reported full fine-tuning only , and five reported full fine-tuning only (37,40,47,48,50). Parameter-efficient approaches included prompt tuning in NeuroSTORM (5), router/adapter training in BrainMoE . Parameter-efficient approaches included prompt tuning in NeuroSTORM (5), router/adapter training in BrainMoE (34), graph prompt tuning in BrainGFM , graph prompt tuning in BrainGFM (31), and LoRA alongside full fine-tuning in Brain-OF and fMRI-LM , and LoRA alongside full fine-tuning in Brain-OF and fMRI-LM (14,42). Seven did not state which parameters were updated, and five were abstract-level reports. Only studies reporting both fine-tuning and probing permit within-study comparison of adaptation requirements.. Seven did not state which parameters were updated, and five were abstract-level reports. Only studies reporting both fine-tuning and probing permit within-study comparison of adaptation requirements.

### Zero-shot and few-shot evaluation

Zero-shot evaluation uses no task-specific training examples, whereas few-shot evaluation uses a limited number (6). Few-shot evaluation may involve fine-tuning or parameter-free adaptation and is therefore distinct from fine-tuning itself.

Source-defined zero-shot evaluation was reported for 14 models (37.8%) and few-shot evaluation for seven (18.9%), with three reporting both (Figure 8). Neither was explicitly reported for 19 models (51.4%).). Neither was explicitly reported for 19 models (51.4%).

These labels summarize reporting, not identical protocols or demonstrated capability. Thus, zero-and few-shot evaluations were less frequently reported than fine-tuning; "Neither" means no explicit report in the extracted sources, not inability to perform under those settings.

### Evaluation metrics

Pretraining losses included masked-input reconstruction (mean squared, L1, or Smooth-L1), contrastive terms, latent prediction, diffusion noise prediction, autoregressive prediction, link prediction, and supervised cross-entropy or regression, often in combination (Supplementary Tables S3 and and S4).).

Among 32 models reporting downstream metrics, accuracy appeared in 28, regression error in 19, correlation or R² in 18, F1 in 13, and area under the receiver operating characteristic curve in 11.

Generation and encoding studies also used Pearson correlation, SSIM, and PSNR (21,44,50)..

Differences in metrics, atlases, and splits preclude pooled performance estimates or ranking.

### Downstream tasks and clinical/non-clinical application categories

The eight-category framework produced 73 model-category assignments across the 37 models, with each model counted once per applicable category (Figures 9 and and 10). Assignments summarize category coverage, not individual task counts. ). Assignments summarize category coverage, not individual task counts.

### Discussion

### Summary of findings

The 37 models varied substantially in pretraining data, representations, architectures, and applications.

The concentration of recorded dates in 2025 indicates rapid expansion of the eligible inventory, although mixed date definitions preclude a precise growth estimate. These findings describe design choices and evaluation coverage, not improvements in performance or clinical usefulness.

### Pretraining data and scale

Pretraining scale requires complementary measures. Unique participants describe cohort size and dataset counts describe source breadth; neither establishes population diversity or generalization.

Datasets may overlap or sample similar populations, while a large cohort may share one acquisition setting. Demographics and acquisition characteristics are therefore essential context.

Concentration in HCP and UK Biobank makes cohort composition especially important. Dataset-use frequencies do not describe demographic or clinical composition. Claims of clinical transfer require model-level comparison of pretraining and evaluation cohorts, including participant overlap, age, clinical characteristics, sites, scanners, and acquisition protocols.

Thirty-six models were assigned to acquisition categories containing resting-state fMRI, including 17 with task data. These categories do not quantify the balance or sampling weights of data types in mixed corpora, which should be reported to clarify what functional information models learn.

Participants, sessions, runs, scans, and recording duration are not interchangeable. Reporting standards should distinguish unique participants from repeated measurements, provide modality-specific totals, address duplication across releases, and identify quantities unavailable from source reports.

### Learning objectives and architectures

Self-supervision was primary in 28 models and included in five hybrids. It allows pretraining on imaging data without labels, an advantage when annotations are limited, but its prevalence does not demonstrate superior transfer compared with other paradigms.

Pretraining objectives were less consistent: masked autoencoding appeared in nine models, and only identical source labels were combined. Differently named objectives may share targets or losses.

Concept-based grouping alongside original labels and explicit descriptions of combined losses would support comparison.

Transformers appeared in 29 models, but backbone prevalence does not identify the best design. Models within a family differed in backbone modifications, input representation, tokenization, positional encoding, and learning strategy; these choices may be as consequential as the backbone itself.

Voxel-level data, regional time series, connectivity matrices, and cortical surfaces retain different signal properties and computational demands. Evaluation should distinguish effects of representation, preprocessing, pretraining data, and adaptation from backbone effects.

### Evaluation and benchmarking evidence

Some comparative evidence exists. NeuroSTORM evaluated its Mamba model across several downstream tasks (5). CortexMAE's Brainmarks benchmark applied consistent probes: no model led overall in trait prediction, models did not reliably outperform a simple functional-connectivity baseline, and CortexMAE performed substantially better in cognitive-state decoding (39). These results are protocol-specific. Complete-system comparisons should be distinguished from controlled tests of individual components.. These results are protocol-specific. Complete-system comparisons should be distinguished from controlled tests of individual components.

Structural MRI offers a useful benchmarking example. Encin et al. (63) evaluated four foundation models with common frozen-feature probes across PPMI, HBN, and NKI, using FreeSurfer morphometry as a domain baseline and excluding models pretrained on PPMI from its evaluation. Performance varied by model, task, and dataset. Although outside our fMRI-pretraining eligibility, this study illustrates common probes, competitive baselines, overlap checks, preprocessing sensitivity analyses, and open evaluation infrastructure. evaluated four foundation models with common frozen-feature probes across PPMI, HBN, and NKI, using FreeSurfer morphometry as a domain baseline and excluding models pretrained on PPMI from its evaluation. Performance varied by model, task, and dataset. Although outside our fMRI-pretraining eligibility, this study illustrates common probes, competitive baselines, overlap checks, preprocessing sensitivity analyses, and open evaluation infrastructure.

Acquisition effects also require direct testing. Tao et al. (64) found that site-related variability in BrainLM and SwiFT embeddings often dominated diagnosis-related information across multisite datasets, indicating that learned site differences could affect cross-site performance. Clinical readiness additionally requires evidence of clinical value, workflow integration, and responsible AI, as outlined by REAL-FM found that site-related variability in BrainLM and SwiFT embeddings often dominated diagnosis-related information across multisite datasets, indicating that learned site differences could affect cross-site performance. Clinical readiness additionally requires evidence of clinical value, workflow integration, and responsible AI, as outlined by REAL-FM (65)..

The secondary extraction reinforces these gaps: harmonization was applied in one model and omitted in six, TR was unreported for 23, and only eight compared full fine-tuning with frozen-encoder probing.

Routine reporting of TR, parcellation, preprocessing, harmonization, and adaptation would improve comparability.

### Adaptation and transfer

Fine-tuning was reported in 30 models, indicating at least one downstream evaluation involving parameter updates. Task-level reporting remains necessary to compare adaptation protocols and labeling requirements.

Adaptation can be viewed as a continuum from full fine-tuning through few-shot learning to zero-shot evaluation. Fourteen models reported zero-shot and seven few-shot evaluation, with three reporting both and 19 reporting neither. These are evaluation coverage counts, not evidence that untested models lack such capabilities.

Assessing sample-efficient transfer requires absolute training-set sizes, class balance, updated parameters, and model-selection data. Learning curves across sample sizes, with training-from-scratch and simple-feature baselines, would separate benefits of pretraining from those of adaptation.

### Clinical relevance

Application counts also depend on the counting unit. Brain-behavior/demographics associations, diagnosis, and brain activity/state decoding accounted for 62 of 73 model-category assignments (84.9%).

Multiple tasks within one category do not necessarily demonstrate broad transfer, and category frequencies do not capture evaluation difficulty or quality.

Clinical evaluation was concentrated on diagnosis. Among 27 clinically applied models, 24 addressed diagnostic tasks; severity, susceptibility/risk, prognostic, and predictive tasks together contributed five assignments from five models: BrainLM and GenBrain for severity (9,44), MeTSK for susceptibility/risk , MeTSK for susceptibility/risk (22), Brain-JEPA for prognosis , Brain-JEPA for prognosis (26), and FVB for treatment response , and FVB for treatment response (48). Brain-data generation and forecasting appeared in six models. Diagnostic accuracy alone does not establish clinical utility; broader clinical tasks and decision-relevant validation are needed.. Brain-data generation and forecasting appeared in six models. Diagnostic accuracy alone does not establish clinical utility; broader clinical tasks and decision-relevant validation are needed.

FVB extends beyond cohort-level prediction by fine-tuning on an individual's pretreatment resting-state fMRI and combining simulation-derived features with baseline severity to predict response to temporalinterference or deep-brain stimulation (48). However, all participants received stimulation, without a nostimulation or alternative-treatment comparison group. Its C8 assignment therefore reflects the stated treatment-response purpose, not demonstrated treatment-effect modification.. However, all participants received stimulation, without a nostimulation or alternative-treatment comparison group. Its C8 assignment therefore reflects the stated treatment-response purpose, not demonstrated treatment-effect modification.

Application coverage is not clinical reliability. This review cannot rank readiness because it did not consistently synthesize calibration, uncertainty, clinical comparators, external validation, or performance in populations unlike the pretraining data. Those elements, together with site-effect checks (64), are necessary before clinical use (Table 2).).

### Domain

Minimum information to report What it helps distinguish Pretraining data Dataset and release; unique participants; repeated measurements; modality-specific totals; overlap checks Data volume from participant and population breadth Representation Whether fMRI is an input or target; modality compatibility; preprocessing and sensitivity checks; voxel, atlas, connectivity or surface representation; tokenization Representation effects from backbone effects Adaptation Probe or learner and hyperparameters; parameters updated; absolute labeled sample size; random seeds; tuning and model-selection data Benefits of pretraining from the adaptation procedure Evaluation independence Participant, site, scanner and temporal separation; pretraining overlap; external or cross-dataset cohorts; batch-effect checks Within-dataset prediction from transfer Clinical task Population; endpoint; time horizon; intended decision; comparator Diagnostic, risk, prognostic and treatment-response purposes Table 2. Minimum reporting elements for comparable evaluation of fMRI foundation models. The table summarizes information needed to distinguish reported application coverage from evidence of transfer or clinical utility.

### Practical implications

For model selection, application category is only a starting point. Suitability depends on input representation, permitted adaptation, and evaluation in a population and decision setting matched to the intended use (Table 2).).

Code repositories were identified for 24 models (64.9%); independent evaluation of the other 13 depends on published reports. Clinicians should interpret diagnostic benchmarks as research-task evidence and require external validation, calibration, and comparison with current clinical pathways before considering use in care.

### Directions for future work

Priorities are to ( 1

### Limitations

Eligibility required authors to identify their model as a foundation model using fMRI during pretraining.

The inventory therefore excludes related models using different terminology, and inclusion does not independently establish scale, broad transfer, or clinical validity. BrainSF was retained despite subsequent author withdrawal because it met eligibility when identified (25)..

The narrow query, selected sources, and stopping after 309 Google Scholar results may have missed relevant reports; indexing and ranking also limit reproducibility. The English full-text requirement and availability at the search date further constrain coverage and claims of completeness or historical priority.

The synthesis does not provide a harmonized assessment of study quality, clinical validation, or comparative performance; counts cannot establish strength of evidence or clinical benefit. Treatmentresponse prediction does not itself demonstrate causal treatment-specific benefit. Differences in reporting units, source versions, objective terminology, and category assignment also constrain comparison.

Supplementary Table S4 involved single-pass, AI-assisted extraction. FM-APP, BFM, BrainSN, MLGSL, HGFM, SSTFM, and BrainSF could be read only at abstract or repository level; "Not reported" for these models does not establish absence. Input, harmonization, and adaptation classifications should be interpreted descriptively. involved single-pass, AI-assisted extraction. FM-APP, BFM, BrainSN, MLGSL, HGFM, SSTFM, and BrainSF could be read only at abstract or repository level; "Not reported" for these models does not establish absence. Input, harmonization, and adaptation classifications should be interpreted descriptively.

### Conclusion

The 37 included models demonstrate diverse approaches to fMRI pretraining and downstream application, but application breadth has outpaced evidence of generalization and sample-efficient transfer. Pretraining was concentrated in a few dataset families, zero-and few-shot evaluations were reported for a minority, and applications focused mainly on brain-behavior/demographics associations and diagnosis. Meaningful comparison requires transparent data provenance, input and target definitions, adaptation protocols, and evaluation design. Shared benchmarks, standardized splits, varying labeled-sample sizes, strong task-specific baselines, and validation in held-out datasets and clinical populations are needed to establish practical value.

> 1 Figure 1 . Figure 1. Schematic overview of an fMRI foundation model. Models are pretrained on large corpora of brain data (structural MRI [sMRI], fMRI, diffusion MRI [dMRI], electroencephalography [EEG], and magnetoencephalography [MEG]), typically with objectives that differ from the downstream tasks, to learn reusable representations that can be adapted to new participants, datasets, and applications. The schematic is conceptual and shows fMRI as a pretraining input, sometimes alongside other modalities; models that predict fMRI from stimulus representations are discussed separately.

> 2 Figure 2 . Figure 2. Simplified study-selection flow, adapted from PRISMA 2020 (20). Of 307 records screened, 264 were excluded at title and abstract and six at full text; 37 distinct model entries were retained. Reasons are given in the Results.

> Foundation Virtual Brain (FVB) (48) illustrates individualized adaptation: population-level pretraining was followed by patient-specific fine-tuning on pretreatment resting-state fMRI to predict responses to temporal-interference and deep-brain stimulation in Parkinson's disease.

> 3 Figure 3 . Figure 3. Timeline using the model dates recorded in the review. Annual counts are three in 2023, seven in 2024, 21 in 2025, and six through June 30, 2026 (cumulative 3, 10, 31, and 37). Dates mix submission, receipt, and publication events.

> 4 Figure 4 . Figure 4. Recorded pretraining-size and dataset counts for the 37 fMRI foundation models. Bubble size increases with the recorded number of pretraining participants. Daggers mark counts that are not unique-participant totals (MnemoDyn, BrainLM, and Brain-Semantoks; details are in the figure footnote). TRIBE v2 lies on the x-axis because its cohort is 25 subjects. The inset enlarges models with up to 8,300 participants. Brain-OF is plotted at 37 datasets and 32,278 unique participants across fMRI, EEG, and MEG (14). Counts are not harmonized across studies, and dataset count alone does not establish population diversity.

> 5 Figure 5 . Figure 5. Dataset families represented in pretraining across the 37 included models. Sizes beside dataset names are approximate cohort or release sizes, not necessarily the participants used for pretraining (Supplementary TableS1). The inset shows resting-state, mixed resting-state/task, and task-only models.

> 6 Figure 6 . Figure 6. Learning paradigms and pretraining objectives in fMRI foundation models. Numbers beside model names are reference numbers, and numbers beside objectives are model counts. Source objective terminology was retained, with identical terms combined, so counts describe retained labels, not distinct objective families.

> 5 ( 5 ) , SSTFM (30) , MnemoDyn (35) , Brain Harmony (13), CortexMAE (39) , SLIM-Brain (45) and Omni-fMRI (46) . The other seven used variants such as masked ROI modeling, masked edge reconstruction or masked-regressor reconstruction: BrainMass (23), FM-APP (10), BrainGFM (31), BrainSymphony (12), SwiFT V2 (33), BrainMoE (34) and Brain-OF (14) . Contrastive objectives were named in six models: MeTSK (22), FM-APP (10), BrainGFM (31), PI-FC (36), BrainCSD (41) and fMRI-LM (42) . JEPA-type objectives were named in three: Brain-JEPA (26), Brain Harmony (13) and SLIM-Brain (45) .Autoregressive or forecasting objectives were named in six: BrainSF (25), BFM (11), BrainSN (27) , NeuroMamba (38) , fMRI-LM (42) and Foundation Virtual Brain (48), and diffusion-based generative modeling in two: GenBrain (44) and Brain-DiT (49). Nine models named none of these targets and used objectives such as link prediction, graph autoencoding, self-distillation or supervised regression: fMRI-PTE (21), HGFM (24) , GTBFM (29), MLGSL (32), STPTF (37), Large Connectome Model (40), Brain-Semantoks (43), MV-BrainFM (47) and TRIBE v2 (50) . These groups follow the labels as reported and are not a mutually exclusive taxonomy.

> 7 Figure 7 . Figure 7. Architecture classification of the 37 fMRI foundation models. Models were grouped into Transformerbased (29 models, 78.4%), GNN-based (four, 10.8%), Mamba-based (two, 5.4%) and CNN-based (two, 5.4%) families, plus an Other category (MnemoDyn, 2.7%), which uses a wavelet-parameterized operator without attention. Transformer-based models were further grouped into seven subgroups: Standard/Sequence, Vision, Graph, Diffusion (DiT), Mixture-of-Experts, Distance-Biased, and Multi-component Transformer/LLM. Families were not mutually exclusive: BrainSymphony combines Transformer and CNN components, so family counts sum to 38 and percentages use 37 as the denominator.

> 22 ( 22 ) ), hypergraphs (HGFM (24) ), individual-and population-level relationships (MLGSL (32)), or static and dynamic functional representations (STPTF (37)).Other designs adapted the input representation: cortical flat maps in CortexMAE (39) , adaptive patches in Omni-fMRI (46) , cortical alignment and temporal patching in Brain Harmony (13), gradient positioning and spatiotemporal masking in Brain-JEPA (26) , and semantic tokens in Brain-Semantoks (43) .

> 8 Figure 8 . Figure8. Zero-shot and few-shot evaluation in fMRI foundation models. Of the 37 models, 11 reported zeroshot evaluation only, four few-shot only, three both, and 19 (51.4%) neither.

> 109 Figure 10 . 9 . Figure 10. Distribution of the 73 model-category assignments in Figure 9. Categories run clockwise from the top in order C1 to C8, with codes and colors matching Figure 9; the bold line separates non-clinical (C1-C3) from clinical (C4-C8) categories. C3 accounts for 25 assignments (34.2%), C4 for 24 (32.9%) and C2 for 13 (17.8%), together 62 of 73 (84.9%). Percentages use assignments, not the 37 models, as the denominator and may not sum to 100% because of rounding.

> ) evaluate severity, susceptibility/risk, prognostic, and predictive tasks; (2) use shared benchmarks with common probes and training-from-scratch and simple-connectivity baselines (39); (3) test site and acquisition effects and report pretraining-evaluation overlap (63, 64) ; (4) report unique participants, modality-specific totals, and absolute labeled sample sizes; and (5) group objectives by learning target while preserving original labels.

> 1 Table 1 . Foundation models using fMRI during training and identified through June 30, 2026. Rows follow the recorded dates (submission, release, or publication, which are not equivalent events); dates do not identify the version used for every extracted characteristic. Numbered citations identify model reports, and links give access to reports and code. Neuroimaging data are distinguished from other inputs such as language and audiovisual stimuli. Abbreviations: UfMRI, unimodal fMRI (neuroimaging measurements; non-imaging information such as text or demographics is not excluded); sMRI, structural MRI;

## References

- E S Finn, R A Poldrack, J M Shine. [Functional neuroimaging as a catalyst for integrated neuroscience](https://doi.org/10.1038/s41586-023-06670-9). Nature. 2023
- S Ogawa, T M Lee, A R Kay, D W Tank. [Brain magnetic resonance imaging with contrast dependent on blood oxygenation](https://doi.org/10.1073/pnas.87.24.9868). Proc Natl Acad Sci U S A. 1990
- B Biswal, F Z Yetkin, V M Haughton, J S Hyde. [Functional connectivity in the motor cortex of resting human brain using echo-planar MRI](https://doi.org/10.1002/mrm.1910340409). Magn Reson Med. 1995
- J Gao, B Ge, N Qiang, S Zhao. [3D masked autoencoder with spatiotemporal transformer for modeling of 4D fMRI data](https://doi.org/10.1016/j.media.2025.103861). Med Image Anal. 2026
- C Wang, Y Jiang, Z Peng, C Li, C B Bang, L Zhao. [Towards a general-purpose foundation model for functional MRI analysis](https://doi.org/10.1038/s41551-026-01666-y). Nat Biomed Eng. 2026
- On the Opportunities and Risks of Foundation Models. 2026
- Y Lecun, Y Bengio, G Hinton. [Deep learning](https://doi.org/10.1038/nature14539). Nature. 2015
- A Abrol, Z Fu, M Salman, R Silva, Y Du, S Plis. [Deep learning encodes robust discriminative neuroimaging representations to outperform standard machine learning](https://doi.org/10.1038/s41467-020-20655-6). Nat Commun. 2021
- Ortega Caro, J De Oliveira Fonseca, A H Rizvi, S Rosati, M Averill, C Cross, J. BrainLM: A foundation model for brain activity recordings. International Conference on Learning Representations. 2024
- Z He, W Li, Y Liu, X Liu, J Han, T Zhang. [FM-APP: Foundation Model for Any Phenotype Prediction via fMRI to sMRI Knowledge Transfer](https://doi.org/10.1109/TMI.2024.3506734). IEEE Transactions on Medical Imaging. 2025
- Mjd Bayazi, H Ghonia, R Riachi, B Aristimunha, A Khorasani, M R Arefin. General-Purpose Brain Foundation Models for Time-Series Neuroimaging Data. NeurIPS 2024 Workshop on Time Series in the Age of Large Models (TSALM). 2026
- A parameter-efficient multimodal foundation model for brain dynamics with limited data. 2026
- A Multimodal Foundation Model Unifying Morphology and Function into 1D Tokens. 2026
- Brain-OF: An Omnifunctional Foundation Model for fMRI, EEG and MEG. 2026
- S Ghamizi, G Kanli, Y Deng, V Palissot, M Perquin, O Keunen. [Foundation models for brain imaging: A systematic review](https://doi.org/10.1016/j.neuroimage.2026.121877). NeuroImage. 2026
- S Yang, X Huang, D Bernardo, J E Ding, A Michael, G Wang. Large-scale AI and foundation models for neuroscience: A comprehensive review. Meta-Radiology. 2026
- 10.1016/j.metrad.2026.100224
- Representation, Alignment, and Generation: A Comprehensive Survey of Foundation Models for Non-Invasive Brain Decoding. bioRxiv [Internet]. 2026 [cited. 2026
- Transformers for fMRI analysis: from spatiotemporal modeling to brain foundation models. Front Neuroinform. 1920
- Fda-Nih Biomarker, Working Group, Glossary. BEST (Biomarkers, EndpointS, and other Tools) Resource
- Silver Spring (MD): Food and Drug Administration
- 2016
- M J Page, J E Mckenzie, P M Bossuyt, I Boutron, T C Hoffmann, C D Mulrow. [The PRISMA 2020 statement: an updated guideline for reporting systematic reviews](https://doi.org/10.1136/bmj.n71). BMJ. 2021
- A Large-scale fMRI Pretrained Transformer Encoder for Multi-Subject Brain Activity Decoding. 2026
- Meta Transfer of Self-Supervised Knowledge: Foundation Model in Action for Post-Traumatic Epilepsy Prediction. 2026
- Y Yang, C Ye, G Su, Z Zhang, Z Chang, H Chen. [Advancing Brain Network Analysis for Diagnosis With Large-Scale Self-Supervised Learning](https://doi.org/10.1109/TMI.2024.3414476). IEEE Transactions on Medical Imaging. 2024
- X Han, R Xue, J Feng, Y Feng, S Du, J Shi. [Hypergraph Foundation Model for Brain Disease Diagnosis](https://doi.org/10.1109/TNNLS.2025.3554755PubMed). IEEE Trans Neural Netw Learn Syst. 2025
- A Foundation Model for Whole Brain Functional Signals Forecasting. 2024
- Brain-JEPA: Brain Dynamics Foundation Model with Gradient Positioning and Spatiotemporal Masking. 2026
- L Yang, L Guo, Y Yuan, J Han, X Hu, T Zhang. [A Foundational fMRI Model for Representing Continuous Brain States](https://doi.org/10.1109/JBHI.2025.3569627). IEEE Journal of Biomedical and Health Informatics. 2025
- A Foundational Brain Dynamics Model via Stochastic Optimal Control. 2026
- Y Wang, V D Calhoun, G D Pearlson, P Kochunov, Tgm Van Erp, Y Du. [A graph transformer-based foundation model for brain functional connectivity network](https://doi.org/10.1016/j.patcog.2025.111988). Pattern Recognit. 2026
- M Ferrante, S Iervese, L Astolfi, N Toschi. [Self-Supervised Transformer-Based Foundation Model for functional Magnetic resonance Imaging](https://doi.org/10.1109/EMBC58623.2025.11254125PubMed). Annu Int Conf IEEE Eng Med Biol Soc. 2025
- A Brain Graph Foundation Model: Pre-Training and Prompt-Tuning across Broad Atlases and Disorders. 2026
- Y Lin, J Feng, X Chen, R Xue, J Jiang, Z Tian. [Multi-level graph self-supervised learning for multi-modal medical corpus construction](https://doi.org/10.1016/j.patcog.2025.112113). Pattern Recognition. 2026
- J Choi, H Wang, J Kwon, S Yoo, J Cha. SwiFT V2: Towards Large-scale Foundation Model for Functional MRI. Conference on Cognitive Computational Neuroscience (CCN). 2025
- Z Wei, Dan T Chen, T Wu, G Brainmoe. Cognition Joint Embedding via Mixture-of-Expert Towards Robust Brain Foundation Model. Advances in Neural Information Processing Systems. 2025
- S Pal, V Luong, H Lee, T Dan, G Wu, R Davidson. Learning Resting State Dynamics from 40K fMRI Sequences. International Conference on Learning Representations (ICLR). 2026
- PI-FC: Pre-training Individual-specific Functional Connectome through State-invariant Contrastive Learning [Internet]. bioRxiv; 2025 [cited. 2026
- Z Li, Z Zhu, Y Bai, Q Li, X ; Wu, J C Gee, D C Alexander, J Hong, J E Iglesias, C H Sudre, A Venkataraman. [Spatio-Temporal Pre-Trained Foundation Model for Neural Decoding with Fine-Grained Optimization](https://doi.org/10.1007/978-3-032-04947-6_58). Medical Image Computing and Computer Assisted Intervention -MICCAI 2025. 2026
- J Choi, D K Park, J Kwon, S Yoo, J Cha, Neuromamba. A State-Space Foundation Model for Functional MRI. NeurIPS 2025 Workshop on Foundation Models for the Brain and Body. 2026
- Scaling Vision Transformers for Functional MRI with Flat Maps. 2026
- Z Wei, T Dan, G Wu. [Large Connectome Model: An fMRI Foundation Model of Brain Connectomes Empowered by Brain-Environment Interaction in Multitask Learning Landscape](https://doi.org/10.1609/aaai.v40i3.37198). Proceedings of the AAAI Conference on Artificial Intelligence. 2026
- BrainCSD: A Hierarchical Consistency-Driven MoE Foundation Model for Unified Connectome Synthesis and Multitask Brain Trait Prediction. 2026
- Towards a Universal Foundation Model for Language-Aligned fMRI Understanding. 2026
- Learning Semantic Tokens of Brain Dynamics with a Self-Distilled Foundation Model. 2026
- A Generative Foundation Model of Multimodal Brain Imaging. 2026
- SLIM-Brain: A Data-and Training-Efficient Foundation Model for fMRI Data Analysis. 2026
- Omni-fMRI: A Universal Atlas-Free fMRI Foundation Model. 2026
- Toward a Multi-View Brain Network Foundation Model: Cross-View Consistency Learning Across Arbitrary Atlases. 2026
- Predicting Neuromodulation Outcome for Parkinson's Disease with Generative Virtual Brain Model. 2026
- A Universal Multi-state fMRI Foundation Model with Metadata-Conditioned Pretraining. 2026
- A foundation model of vision, audition, and language for in-silico neuroscience. 2026
- D C Van Essen, S M Smith, D M Barch, Tej Behrens, E Yacoub, K Ugurbil. [The WU-Minn Human Connectome Project: An Overview](https://doi.org/10.1016/j.neuroimage.2013.05.041). Neuroimage. 2013
- K L Miller, F Alfaro-Almagro, N K Bangerter, D L Thomas, E Yacoub, J Xu. [Multimodal population brain imaging in the UK Biobank prospective epidemiological study](https://doi.org/10.1038/nn.4393). Nat Neurosci. 2016
- B J Casey, T Cannonier, M I Conley, A O Cohen, D M Barch, M M Heitzeg. [The Adolescent Brain Cognitive Development (ABCD) study: Imaging acquisition across 21 sites](https://doi.org/10.1016/j.dcn.2018.03.001). Dev Cogn Neurosci. 2018
- Di Martino, A Yan, C G Li, Q Denio, E Castellanos, F X Alaerts, K. [The autism brain imaging data exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism](https://doi.org/10.1038/mp.2013.78). Mol Psychiatry. 2014
- S G Mueller, M W Weiner, L J Thal, R C Petersen, C Jack, W Jagust. [The Alzheimer's disease neuroimaging initiative](https://doi.org/10.1016/j.nic.2005.09.008). Neuroimaging Clin N Am. 2005
- Pubmed 16443497 PMC2376747
- K Marek, D Jennings, S Lasch, A Siderowf, C Tanner, T Simuni. [The Parkinson Progression Marker Initiative (PPMI)](https://doi.org/10.1016/j.pneurobio.2011.09.005PubMed). Progress in neurobiology. 2011
- Masked Autoencoders Are Scalable Vision Learners. 2026
- A Simple Framework for Contrastive Learning of Visual Representations. 2026
- Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. 2026
- Unsupervised Visual Representation Learning by Context Prediction. 2016
- Attention Is All You Need. 2026
- Linear-Time Sequence Modeling with Selective State Spaces. 2026
- A comparative evaluation of structural MRI foundation models for age, sex, and body-mass index predictions. 2026
- 10.64898/2026.05.15.725427 doi:10.64898/2026.05.15.725427
- Batch Effects In Brain Foundation Model Embeddings. 2026
- A Muneer, K Zhang, I Hamdi. [Foundation models in biomedical imaging: turning hype into reality](https://doi.org/10.1038/s41551-026-01762-z). Nat Biomed Eng. 2026
- 2026
- HCP Young Adult -Connectome. 2026
- HCP Lifespan Aging and AABC data releases -Connectome. 2026
- Our participants. UK Biobank [Internet]. 2026
- Di Martino, A, O' Connor, D Chen, B Alaerts, K Anderson, J S Assaf, M. [Enhancing studies of the connectome in autism using the autism brain imaging data exchange II](https://doi.org/10.1038/sdata.2017.10). Sci Data. 2017
- data release notes. ABCD Study Data Documentation. 2025
- Alzheimer's Disease Neuroimaging Initiative. ADNI [Internet]. 2026
- L A Beckett, N Saito, M C Donohue, D J Harvey. [Alzheimer's Disease Neuroimaging Initiative. Contributions of the ADNI Biostatistics Core](https://doi.org/10.1002/alz.14159). Alzheimers Dement. 2024
- [ADHD-200 Global Competition: diagnosing ADHD using personal characteristic data can outperform resting state fMRI measurements](https://doi.org/10.3389/fnsys.2012.00069/full). Frontiers. 2026
- Data Dashboard | Parkinson's Precision Medicine Initiative. 2026
- PPMI Study Annual Meeting. 2026
- The Amsterdam Open MRI Collection, a set of multimodal MRI datasets for individual difference analyses. Sci Data. 2021
- J Ge, G Yang, M Han, S Zhou, W Men, L Qin. [Increasing diversity in connectomics with the Chinese Human Connectome Project](https://doi.org/10.1038/s41593-022-01215-1). Nat Neurosci. 2023
- Cam-Can Shafto, M A Tyler, L K Dixon, M Taylor, J R Rowe, J B. [The Cambridge Centre for Ageing and Neuroscience (Cam-CAN) study protocol: a cross-sectional, lifespan, multidisciplinary examination of healthy cognitive ageing](https://doi.org/10.1186/s12883-014-0204-1). BMC Neurol. 2014
- J R Taylor, N Williams, R Cusack, T Auer, M A Shafto, M Dixon. [The Cambridge Centre for Ageing and Neuroscience (Cam-CAN) data repository: Structural and functional MRI, MEG, and cognitive data from a crosssectional adult lifespan sample](https://doi.org/10.1016/j.neuroimage.2015.09.018). NeuroImage. 2017
- An open resource for transdiagnostic research in pediatric mental health and learning disorders. Sci Data. 2017
- Healthy Brain Network Data Release 11.0 [Internet]. 2026
- Open Access Series of Imaging Studies (OASIS) [Internet]. 2024
- DIRECT consortium and the REST-meta-MDD project: towards neuroimaging biomarkers of major depressive disorder | Psychoradiology | Oxford Academic. 2026
- C G Yan, X Chen, L Li, F X Castellanos, T J Bai, Q J Bo. [Reduced default mode network functional connectivity in patients with recurrent major depressive disorder](https://doi.org/10.1073/pnas.1900390116). Proc Natl Acad Sci U S A. 2019
- A J Holmes, M O Hollinshead, O' Keefe, T M Petrov, V I Fariello, G R Wald, L L. [Brain Genomics Superstruct Project initial data release with structural, functional, and behavioral measures. Sci Data](https://doi.org/10.1038/sdata.2015.31). Jul. 2015
- P Gao, H M Dong, S M Liu, X R Fan, C Jiang, Y S Wang. [A Chinese multi-modal neuroimaging data release for increasing diversity of human brain mapping](https://doi.org/10.1038/s41597-022-01413-3). Sci Data. 2022
- The "Narratives" fMRI dataset for evaluating models of naturalistic language comprehension. Sci Data. 2021
- D Wei, K Zhuang, L Ai, Q Chen, W Yang, W Liu. [Structural and functional brain scans from the crosssectional Southwest University adult lifespan dataset](https://doi.org/10.1038/sdata.2018.134). Sci Data. 2018
- X N Zuo, J S Anderson, P Bellec, R M Birn, B B Biswal, J Blautzik. [An open science resource for establishing reliability and reproducibility in functional connectomics](https://doi.org/10.1038/sdata.2014.49). Sci Data. 2014
- B B Biswal, M Mennes, X N Zuo, S Gohel, C Kelly, S M Smith. [Toward discovery science of human brain function](https://doi.org/10.1073/pnas.0911855107). Proc Natl Acad Sci U S A. 2010
- A mind-brain-body dataset of MRI, EEG, cognition, emotion, and peripheral physiology in young and old adults. Sci Data. 2019
- 2026
- CONP Portal. 2026
- Parkinson's Disease Datasets -Neurocon
- W Liu, D Wei, Q Chen, W Yang, J Meng, G Wu. [Longitudinal test-retest neuroimaging data from healthy young adults in southwest China](https://doi.org/10.1038/sdata.2017.17). Sci Data. 2017
- CONP Portal. 2026
- Parkinson's Disease Datasets -Taowu
