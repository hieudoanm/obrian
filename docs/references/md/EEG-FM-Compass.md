---
title: 'EEG-FM-Compass: progress, benchmarking and future directions for EEG foundation models'
authors: 'Dingkun Liu, Yuheng Chen, Zhu Chen, Zhenyao Cui, Yaozhi Wen, Jiayu An, Jingwei Luo, Dongrui Wu, Encoder Decoder'
year: 2026
doi: '10.1093/nsr/nwag466'
doi_link: 'https://doi.org/10.1093/nsr/nwag466'
---

# EEG-FM-Compass: progress, benchmarking and future directions for EEG foundation models

**Authors:** Dingkun Liu, Yuheng Chen, Zhu Chen, Zhenyao Cui, Yaozhi Wen, Jiayu An, Jingwei Luo, Dongrui Wu, Encoder Decoder

## Abstract

Electroencephalography (EEG) foundation models (FMs) have recently emerged as a promising paradigm for brain-computer interfaces, aiming to learn transferable neural representations from large-scale heterogeneous recordings. Despite rapid progress, a fair and comprehensive comparison of existing EEG FMs is still lacking, owing to inconsistent pre-training objectives, preprocessing choices and downstream evaluation protocols. To fill this gap, we present EEG-FM-Compass. We first review 55 representative models and organize their design choices into a unified taxonomic framework including data standardization, model architectures and self-supervised pre-training strategies. We then evaluate 12 open-source FMs and competitive specialist baselines across 13 EEG datasets spanning 9 brain-computer interface paradigms. Emphasizing real-world deployments, we consider both cross-subject generalization under a leave-one-subject-out protocol and rapid calibration under a within-subject few-shot setting. We further compare full-parameter fine-tuning with linear probing to assess the transferability of pre-trained representations, and examine the relationship between model scale and downstream performance. Our results indicate that (i) linear probing is frequently insufficient; (ii) specialist models trained from scratch remain competitive across many tasks; and (iii) larger FMs do not necessarily yield better generalization performance under current data regimes and training practices.

## Article

### INTRODUCTION

Brain-computer interfaces (BCIs) establish a direct communication pathway between the brain and external devices, by decoding various brain signals [1 ]. They can be diagnostic and therapeutic tools for a wide range of neurological and psychiatric diseases, e.g., epilepsy . They can be diagnostic and therapeutic tools for a wide range of neurological and psychiatric diseases, e.g., epilepsy [2 ], disorder of consciousness , disorder of consciousness [3 ] and mood disorders and mood disorders [4 ], and can support communications and interactions for individuals with severe motor or speech impairments , and can support communications and interactions for individuals with severe motor or speech impairments [5 ] caused by amyotrophic lateral sclerosis, brainstem stroke, high level spinal cord injury, etc. caused by amyotrophic lateral sclerosis, brainstem stroke, high level spinal cord injury, etc.

BCI systems are commonly categorized into invasive, non-invasive and partially invasive systems. This paper focuses on non-invasive BCIs, which do not require implanting sensors inside the brain. Electroencephalography (EEG), recorded by electrodes placed on the scalp, is one of the most widely used signal modalities in non-invasive BCIs because of its millisecond-level temporal resolution, portability and relatively low acquisition cost [6 ]..

Classical EEG-based BCI paradigms include motor imagery (MI), steady-state visual evoked potentials (SSVEPs), event-related potentials (ERPs), epilepsy recognition, and so on. Recent years have witnessed some emerging paradigms that target higher level cognitive states, such as mental workload [7 ] and imagined speech and imagined speech [8 ,9 ]. Together, these developments underscore the potential of EEG as a versatile interface to motor, perceptual, cognitive, and clinical brain states. Deep learning has driven substantial progress in EEG decoding over the past decade. Early convolutional architectures that remain widely used, such as ShallowConvNet and DeepCon-vNet . Together, these developments underscore the potential of EEG as a versatile interface to motor, perceptual, cognitive, and clinical brain states. Deep learning has driven substantial progress in EEG decoding over the past decade. Early convolutional architectures that remain widely used, such as ShallowConvNet and DeepCon-vNet [10 ] and EEGNet and EEGNet [11 ], employ compact spatio-temporal filters to learn discriminative EEG patterns from limited labeled data. Beyond these generic backbones, a large body of paradigmspecific decoders has been developed to encode task-dependent inductive biases. For MI, representative models range from filter-bank and spatial-filter-inspired networks, such as MSF-BCNN , employ compact spatio-temporal filters to learn discriminative EEG patterns from limited labeled data. Beyond these generic backbones, a large body of paradigmspecific decoders has been developed to encode task-dependent inductive biases. For MI, representative models range from filter-bank and spatial-filter-inspired networks, such as MSF-BCNN [12 ] and FBCNet and FBCNet [13 ], to convolutional-Transformer hybrids such as EEG Conformer , to convolutional-Transformer hybrids such as EEG Conformer [14 ] that couple local temporal filtering with global dependency modeling. For ERP, P300 and RSVP target detection, architectures such as HDNN and CNN4EEG that couple local temporal filtering with global dependency modeling. For ERP, P300 and RSVP target detection, architectures such as HDNN and CNN4EEG [15 ], EEG-Inception , EEG-Inception [16 ] and MOCNN and MOCNN [17 ] exploit hierarchical convolutions, inception-style temporal filters and multi-scale feature extraction to improve single-trial event decoding. For emotion recognition and cognitivestate decoding, graph-and attention-based models, including DGCNN exploit hierarchical convolutions, inception-style temporal filters and multi-scale feature extraction to improve single-trial event decoding. For emotion recognition and cognitivestate decoding, graph-and attention-based models, including DGCNN [18 ], RGNN , RGNN [19 ] and LGGNet and LGGNet [20 ], capture functional relations among EEG channels and brain regions. In clinical EEG analysis, specialized architectures have been tai-lored to sleep staging, seizure detection and abnormality assessment, with representative examples, including DeepSleepNet , capture functional relations among EEG channels and brain regions. In clinical EEG analysis, specialized architectures have been tai-lored to sleep staging, seizure detection and abnormality assessment, with representative examples, including DeepSleepNet [21 ] for sleep staging and SPaRCNet for sleep staging and SPaRCNet [22 ] for seizure and rhythmic/periodic pattern classification. These methods generally outperform classical pipelines that rely on handcrafted features. for seizure and rhythmic/periodic pattern classification. These methods generally outperform classical pipelines that rely on handcrafted features.

Despite these advances, real-world deployment of deep learning models remains challenging. First, most approaches require large amounts of labeled data, whereas EEG acquisition and expert annotation are costly and time-consuming. Second, EEG devices differ widely in channel counts and electrode layouts, and conventional architectures often fail to accommodate heterogeneous inputs [23 ,24 ]. Third, many existing models are trained for a single task with limited capacity and transferability, which restricts their generalization to new BCI paradigms.. Third, many existing models are trained for a single task with limited capacity and transferability, which restricts their generalization to new BCI paradigms.

Built on recent progress in large language models (LLMs) [25 ] and vision large models and vision large models [26 ], EEG foundation models (FMs) , EEG foundation models (FMs) [27 ], as illustrated in Fig. , as illustrated in Fig. 1 , have emerged as a promising direction for addressing these challenges. The core premise is that a model pre-trained on large-scale heterogeneous EEG data can learn generalpurpose representations that transfer effectively to diverse downstream tasks with minimal task-specific adaptation. This paradigm offers a Natl Sci Rev, 2026, Vol. 13, nwag466 principled solution to the data scarcity problem, as self-supervised pre-training can leverage vast amounts of unlabeled recordings that would otherwise remain unutilized. Furthermore, FMs can be designed to accommodate diverse electrode configurations, enabling a single pretrained model to generalize across heterogeneous devices. , have emerged as a promising direction for addressing these challenges. The core premise is that a model pre-trained on large-scale heterogeneous EEG data can learn generalpurpose representations that transfer effectively to diverse downstream tasks with minimal task-specific adaptation. This paradigm offers a Natl Sci Rev, 2026, Vol. 13, nwag466 principled solution to the data scarcity problem, as self-supervised pre-training can leverage vast amounts of unlabeled recordings that would otherwise remain unutilized. Furthermore, FMs can be designed to accommodate diverse electrode configurations, enabling a single pretrained model to generalize across heterogeneous devices.

Numerous EEG FMs were proposed in the past two years, with diverse pre-training objectives, architectures and target applications. Some models focus on general-purpose representation learning across multiple paradigms, whereas others focus on specific clinical or cognitive applications. Pre-training strategies range from masked signal reconstruction and contrastive learning to codebook-based discrete modeling and autoregressive sequence prediction. Architecturally, these models have evolved from Transformerbased encoders to Mamba-based designs that offer improved efficiency for long sequences. The scale of pre-training data has also increased substantially, with some recent models leveraging thousands of hours of EEG recordings from dozens of public datasets.

Unfortunately, different studies evaluated their proposed models on different datasets using inconsistent protocols, making direct comparison difficult. Moreover, several fundamental questions regarding the capabilities and limitations of these models have not been rigorously examined. These considerations motivate the following three research questions in this paper:

Q1. Can EEG FMs extract generalizable EEG representations, so that they can be easily adapted to various different downstream tasks?

Q2. Do EEG FMs consistently and significantly outperform traditional and deep learning methods trained from scratch using only the fine-tuning data?

Q3. Do EEG FMs exhibit behavior consistent with scaling laws? Specifically, do larger model sizes and greater volumes of pre-training data lead to better generalization performance on downstream BCI tasks?

Our main contributions are as follows:

(1) A comprehensive overview of existing EEG FMs.

• We survey 55 EEG FMs, constituting the most comprehensive collection to date.

• We provide a detailed and structured comparison of their technical designs, encompassing basic information, pre-training data scale, preprocessing pipelines, pre-training strategies and architectural choices.

• We propose a unified taxonomic framework for EEG FMs that organizes existing work into a coherent design space.

(2) Fair and comprehensive benchmarking for open source EEG FMs.

• We systematically compare 'full-parameter finetuning' with 'classification head fine-tuning' across various models and tasks to assess whether pre-trained encoders provide broadly transferable EEG representations. Beyond the commonly used leave-one-subject-out (LOSO) scenario, we introduce a within-subject fewshot adaptation scenario in which the finetuning data volume is approximately 1/20-1/100 of that typically used in LOSO protocols, as illustrated in Fig. 2 b and and c..

• We comprehensively compare traditional machine learning methods, convolutional neural network (CNN)-based models and Transformer-based models trained from scratch against fine-tuned EEG FMs to evaluate whether conventional approaches remain competitive.

• We evaluate EEG FMs of varying parameter sizes pre-trained on diverse datasets to investigate whether a larger model necessarily leads to better generalization performance.

The remainder of this paper is organized as follows. Section 'Overview of EEG FMs' reviews 55 different EEG FMs. Section 'Benchmark of EEG FMs' presents the benchmark. Section 'Discussion' points out future research directions. Finally, the section 'Conclusion' draws conclusions.

### OVERVIEW OF EEG FM S

This section introduces the conceptual framework of EEG FMs, provides a comprehensive summary of existing approaches and organizes prevalent pre-training strategies into a unified taxonomic framework, as shown in Fig. 2 a..

### Advances and trends of EEG FMs

Figure 3 presents an overview of the 55 existing EEG FMs. As shown in Fig. presents an overview of the 55 existing EEG FMs. As shown in Fig. 3 a, 16.4% of the surveyed studies were published in 2024 and 67.3% in 2025 or 2026, indicating a clear surge in research activity. This accelerated progress is accompanied by increasing diversity in model scope, signal modalities, backbone architectures, and training methodologies. Table a, 16.4% of the surveyed studies were published in 2024 and 67.3% in 2025 or 2026, indicating a clear surge in research activity. This accelerated progress is accompanied by increasing diversity in model scope, signal modalities, backbone architectures, and training methodologies. Table 1 summarizes the 55 surveyed models in chronological order, reporting the affiliation of the first author, publication date, targeted modality, pre-training data scale, computational cost, and parameter size (bold represents open source). summarizes the 55 surveyed models in chronological order, reporting the affiliation of the first author, publication date, targeted modality, pre-training data scale, computational cost, and parameter size (bold represents open source).

Model scope has begun to bifurcate. As shown in Fig. 3 b, while most studies aim to develop generalized EEG FMs, a non-trivial subset focuses on paradigm-specific FMs. In practical BCI deployment, the target paradigm is often known prior to downstream data collection. Motivated by this observation, paradigm-specific models are pre-trained exclusively on data from a single paradigm to prioritize domain-aligned representation learning, potentially at the expense of cross-paradigm generalizability., while most studies aim to develop generalized EEG FMs, a non-trivial subset focuses on paradigm-specific FMs. In practical BCI deployment, the target paradigm is often known prior to downstream data collection. Motivated by this observation, paradigm-specific models are pre-trained exclusively on data from a single paradigm to prioritize domain-aligned representation learning, potentially at the expense of cross-paradigm generalizability.

The distribution of signal modalities further reflects this diversity. Figure 3 c shows that non-invasive scalp EEG remains the dominant modality, largely because it does not require surgical implantation and is substantially easier 83.6% 12.7% 3.6 % Transformer SSM Others 23.4% 25.5% 25.5% 25.5% > 500 M 50 M -500 M 5 M -50 M < 5 M 52.1% 14.6% 16.7% 16.7% 200 Hz 250 Hz 256 Hz Others 71.7% 7.5% 3 .8 % 17.0% Random Casual Random & Casual Others T U S Z T U E P T U S L T U A B T U E V T U A R P h y s i o n e t M I S E E D S E E D -I V S i e n a 0 5 10 15 20 25 30 Count T U A B T U E V B C I C -I V -2 A P h y s i o n e t M I F A C E D S E E D -V C H B -M I T S E E D S l e e p -E D F H M C 0 5 10 15 20 25 30 Count T U A B T U E V T U E P T U S Z T U S L P h y s i o n e t M I T U A R S E E D B C I C -I V -2 A S E E D -V 0 5 10 15 20 25 30 35 Count i Pre-training dataset usage j Downstream dataset usage k Combined usage a Year of publication b Model scope c Signal modality d Backbone architecture e Model size f EEG resampling rate g Masking strategy h Pre-training objective to collect at scale than invasive recordings. However, scalp EEG signals are attenuated and spatially blurred due to volume conduction through the scalp and skull, which limits both signal strength and spatial resolution shows that non-invasive scalp EEG remains the dominant modality, largely because it does not require surgical implantation and is substantially easier 83.6% 12.7% 3.6 % Transformer SSM Others 23.4% 25.5% 25.5% 25.5% > 500 M 50 M -500 M 5 M -50 M < 5 M 52.1% 14.6% 16.7% 16.7% 200 Hz 250 Hz 256 Hz Others 71.7% 7.5% 3 .8 % 17.0% Random Casual Random & Casual Others T U S Z T U E P T U S L T U A B T U E V T U A R P h y s i o n e t M I S E E D S E E D -I V S i e n a 0 5 10 15 20 25 30 Count T U A B T U E V B C I C -I V -2 A P h y s i o n e t M I F A C E D S E E D -V C H B -M I T S E E D S l e e p -E D F H M C 0 5 10 15 20 25 30 Count T U A B T U E V T U E P T U S Z T U S L P h y s i o n e t M I T U A R S E E D B C I C -I V -2 A S E E D -V 0 5 10 15 20 25 30 35 Count i Pre-training dataset usage j Downstream dataset usage k Combined usage a Year of publication b Model scope c Signal modality d Backbone architecture e Model size f EEG resampling rate g Masking strategy h Pre-training objective to collect at scale than invasive recordings. However, scalp EEG signals are attenuated and spatially blurred due to volume conduction through the scalp and skull, which limits both signal strength and spatial resolution [83 ]. To improve robustness and enrich the supervisory signal, several studies incorporate auxiliary physiological modalities such as electrocardiogram (ECG) . To improve robustness and enrich the supervisory signal, several studies incorporate auxiliary physiological modalities such as electrocardiogram (ECG) [31 ], electromyogram (EMG) , electromyogram (EMG) [40 ] or magnetoencephalography (MEG) or magnetoencephalography (MEG) [53 ], suggesting that representation learning can benefit from correlated biosignals., suggesting that representation learning can benefit from correlated biosignals.

From an architectural perspective, Fig. 3 d indicates that Transformer-based backbones dominate current EEG FMs. Model capacity and training resources, however, exhibit substantial variability rather than a monotonic scaling trend. Figure d indicates that Transformer-based backbones dominate current EEG FMs. Model capacity and training resources, however, exhibit substantial variability rather than a monotonic scaling trend. Figure 3 e reveals a wide distribution of parameter scales, and Table e reveals a wide distribution of parameter scales, and Table 1 confirms that model sizes range from fewer than one million parameters to several billion parameters. confirms that model sizes range from fewer than one million parameters to several billion parameters.

In summary, EEG FMs have entered a phase of rapid exploration characterized by diverse model scopes, modalities, architectures and pre-training strategies. However, existing models employed heterogeneous pre-training objectives and were evaluated under diverse downstream scenarios and fine-tuning protocols, which complicates the derivation of consistent conclusions on the factors that truly drive generalization. This observation motivates the unified framework illustrated in Fig. 2 , which standardizes the major design axes of EEG FMs. The need for systematic comparison further calls for a comprehensive benchmark, which is presented in the section 'Benchmark of EEG FMs'. , which standardizes the major design axes of EEG FMs. The need for systematic comparison further calls for a comprehensive benchmark, which is presented in the section 'Benchmark of EEG FMs'.

### Definition of EEG FMs

EEG FMs aim to learn transferable and generalizable neural representations from large-scale EEG data. In contrast to conventional BCI pipelines that are optimized for a single task and dataset, often through hand-crafted features and supervised training from scratch, EEG FMs are typically pretrained on heterogeneous EEG data collected under different devices and paradigms. After pretraining, they can be adapted to downstream BCI tasks using fine-tuning or prompting, with the expectation of improved generalization and reduced dependence on task-specific labels. Due to their versatility, FMs have become a prominent research direction in the BCI community.

A commonly used definition of an artificial intelligence FM is [84 ] as follows. as follows.

### Definition 1 (FM).

A foundation model is any model that is trained on broad data and can be adapted to a wide range of downstream tasks.

While this definition captures the essence of general purpose FMs, the design of EEG FMs exhibits several domain-specific characteristics:

(1) EEG FMs are pre-trained on large-scale EEG data, including both scalp EEG and intracranial EEG (iEEG). Additionally, other physiological signals such as ECG and EMG may serve as auxiliary data during pre-training. (2) General-purpose FMs are expected to handle highly heterogeneous downstream tasks, such as semantic segmentation, object detection, long-form question answering and video generation [85 ]. In contrast, current EEG FMs primarily target classification tasks across various electrode configurations and BCI paradigms. (3) EEG data acquisition is resource-intensive, requiring participant recruitment, paradigm design and stringent environmental control. As a result, EEG corpora are typically smaller than text or image corpora, and current EEG FMs are often trained with considerably fewer parameters and lower computational budgets.. In contrast, current EEG FMs primarily target classification tasks across various electrode configurations and BCI paradigms. (3) EEG data acquisition is resource-intensive, requiring participant recruitment, paradigm design and stringent environmental control. As a result, EEG corpora are typically smaller than text or image corpora, and current EEG FMs are often trained with considerably fewer parameters and lower computational budgets.

Based on these domain specific considerations, we propose the following definition for EEG FMs.

### Definition 2 (EEG FM). An EEG foundation model is pre-trained on large-scale electrophysiological data, and can be adapted through fine-tuning or prompting to heterogeneous EEG devices and downstream BCI tasks (categories).

### Problem definition

Let the pre-training EEG corpus be D pre = {D (m) } M m=1 , where

$$
D (m) = { X (m) i } N m i=1
$$

, M is the number of EEG datasets, and N m is the number of EEG trials in dataset m. Each raw EEG trial is a multi-channel time series X (m) i ∈ R C m ×T m , where C m is the number of channels and T m is the number of sampled time points.

Let the downstream task be T = { τ j } J j=1 , where each task τ j specifies a paradigm, a device configuration and a label space of size C j . For each task τ j , we define a labeled dataset:

$$
D(τ j ) = D ( j) task = { (X ( j) k , y ( j) k ) } N j k =1 , X ( j) k ∈ R C j ×T j , y ( j) k ∈ { 1 , 2 , . . . , C j } . (1)
$$

We further denote the corpus of all downstream task datasets as

$$
D down = {D ( j) task } J j=1 .
$$

(

An EEG FM is expected to be pre-trained on D pre and then adapted to each downstream task in T . Let f denote a pre-trained model with parameters , which maps an input trial to a predictive distribution over C j classes for task τ j . Let L pre denote a self-supervised pre-training objective defined on the pre-training corpus D pre . The Natl Sci Rev, 2026, Vol. 13, nwag466 pre-training stage estimates

$$
= arg min M m=1 N m i=1 L pre X (m) i ; . (3)
$$

For each downstream task τ j , we split its labeled dataset into a fine-tuning set and a test set:

$$
D ( j) task = D ( j) ft ∪ D ( j) te , ( 4
$$

$$
) D ( j) ft ∩ D ( j) te = ∅ , ( 5
$$

$$
)
$$

with

$$
D ( j) ft = { (X ( j) k , y ( j) k ) } n j k =1 , ( 6
$$

$$
) D ( j) te = { (X ( j) k , y ( j) k ) } Nj k = n j +1 . ( 7
$$

$$
)
$$

We expect a pre-trained model could achieve strong generalization performance on D ( j)

te after fine-tuning on D ( j) ft .

### Data collection and curation

Constructing EEG FMs begins with data collection, where the primary sources include public datasets and self-collected recordings. Figure 3 presents the frequency of dataset usage in pretraining and downstream evaluation across existing EEG FMs. Most existing approaches aim to develop general-purpose models that accommodate various paradigms, and therefore aggregate large volumes of unlabeled data spanning diverse tasks for pre-training. presents the frequency of dataset usage in pretraining and downstream evaluation across existing EEG FMs. Most existing approaches aim to develop general-purpose models that accommodate various paradigms, and therefore aggregate large volumes of unlabeled data spanning diverse tasks for pre-training.

However, directly downloaded EEG data often exhibit inconsistent quality, including recordings from poor-performing subjects, corrupted channels and various artifacts. Curating a large-scale, high-quality dataset is therefore critical for effective FM training [45 ,86 ]. Common curation strategies include subject-level screening to exclude participants with abnormally low task performance or excessive noise, and channel-level screening to remove channels exhibiting persistent artifacts or disconnections. Filtering out such noisy data facilitates more stable optimization and improves the quality of learned representations.. Common curation strategies include subject-level screening to exclude participants with abnormally low task performance or excessive noise, and channel-level screening to remove channels exhibiting persistent artifacts or disconnections. Filtering out such noisy data facilitates more stable optimization and improves the quality of learned representations.

### Data preprocessing

EEG signals exhibit substantial variability across subjects and devices. Variations in electrode placement, impedance, environmental noise and physiological state can induce considerable distribution shifts, which may impair large-scale pre-training and downstream transfer. Therefore, EEG FM pipelines incorporate preprocessing and normalization to reduce nuisance variability and stabilize optimization. Detailed preprocessing configurations are summarized in [Section A1](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) of the supplementary information. of the supplementary information.

To maintain notational consistency throughout this section, we denote a raw EEG trial by X ∈ R C×T and use the symbol X for the model input after preprocessing. Specifically, we define a preprocessing operator

$$
X = G(X ) , ( 8
$$

$$
)
$$

where G represents a specific alignment or normalization strategy. Channel unification . EEG signals exhibit substantial spatial heterogeneity because different devices adopt different electrode layouts, channel counts, reference schemes and recording protocols. This heterogeneity makes it difficult to directly reuse conventional task-specific models across datasets. Transformer-based and sequencebased backbones can in principle process variablelength token sequences, but EEG channel tokens are not exchangeable: their meaning depends on electrode location, montage and neurophysiological context. Among the surveyed EEG FMs, channel unification strategies can be summarized into the following categories. (1) Fixed or common-montage modeling. A straightforward strategy is to restrict pre-training to a fixed set of channels or to datasets that share a common montage, typically using standard 10-20 clinical EEG configurations. This simplifies cross-dataset alignment but discards recordings or channels that do not match the selected montage and limits transfer to unseen electrode layouts. Representative models include BENDR [28 ], Mentality , Mentality [34 ], CBraMod , CBraMod [45 ], CodeBrain , CodeBrain [55 ] and DIVER-0 and DIVER-0 [56 ]. (2) Canonical template or region-level remapping.. (2) Canonical template or region-level remapping.

Another strategy maps heterogeneous channels into a predefined template space. This can be implemented by selecting channels that match a canonical montage, interpolating or aligning channels to a standard layout or grouping electrodes into anatomically motivated brain regions. Compared with fixed-montage modeling, this strategy provides more explicit spatial normalization, but the resulting representation remains constrained by the chosen template or region definition. Representative models include LEAD [47 ], MIRepNet , MIRepNet [61 ], ELASTIQ , ELASTIQ [69 ], DMAE-EEG , DMAE-EEG [59 ], EpilepsyFM , EpilepsyFM [65 ],,

$$
Natl Sci Rev, 2026, Vol. 13, nwag466
$$

CSBrain [58 ], BrainPro , BrainPro [67 ] and Uni-NTFM and Uni-NTFM [68 ]. (3) Channel-wise or single-channel modeling. Some models avoid strict montage unification by processing each channel independently or by tokenizing single-channel signals before cross-channel aggregation. This design is naturally robust to missing channels and varying channel counts, because the model can operate on arbitrary subsets of electrodes. However, it may require additional mechanisms to recover inter-channel spatial interactions. Representative models include BIOT . (3) Channel-wise or single-channel modeling. Some models avoid strict montage unification by processing each channel independently or by tokenizing single-channel signals before cross-channel aggregation. This design is naturally robust to missing channels and varying channel counts, because the model can operate on arbitrary subsets of electrodes. However, it may require additional mechanisms to recover inter-channel spatial interactions. Representative models include BIOT [31 ], BrainGPT , BrainGPT [43 ], SingLEM , SingLEM [66 ], TFM , TFM [50 ] and BioCodec and BioCodec [70 ]. (4) Learnable channel embeddings and local spatial encodings. Several EEG FMs inject channel identity or local spatial information through learnable channel embeddings, electrode IDs, local electrode convolutions or positional encodings. This strategy preserves channelspecific information and is easy to integrate with Transformer backbones. However, if the embedding is tied to a fixed channel vocabulary or electrode index, its ability to generalize to unseen layouts is limited. Representative models include LaBraM . (4) Learnable channel embeddings and local spatial encodings. Several EEG FMs inject channel identity or local spatial information through learnable channel embeddings, electrode IDs, local electrode convolutions or positional encodings. This strategy preserves channelspecific information and is easy to integrate with Transformer backbones. However, if the embedding is tied to a fixed channel vocabulary or electrode index, its ability to generalize to unseen layouts is limited. Representative models include LaBraM [33 ], Neu-roLM , Neu-roLM [39 ], EEGPT , EEGPT [42 ], CBraMod , CBraMod [45 ] and DIVER-0 and DIVER-0 [56 ]. (5) Coordinate-aware spatial encoding. A more flexible strategy encodes electrode coordinates or sensor metadata directly. Instead of relying only on channel names or indices, these models use physical electrode positions, pairwise distances, sensor type or 3D geometry to construct spatially aware representations. This design better supports heterogeneous and previously unseen electrode configurations. Representative models include HEAR . (5) Coordinate-aware spatial encoding. A more flexible strategy encodes electrode coordinates or sensor metadata directly. Instead of relying only on channel names or indices, these models use physical electrode positions, pairwise distances, sensor type or 3D geometry to construct spatially aware representations. This design better supports heterogeneous and previously unseen electrode configurations. Representative models include HEAR [71 ], REVE , REVE [74 ], EEG-X , EEG-X [78 ], SAMBA , SAMBA [79 ], DeeperBrain , DeeperBrain [80 ], NeurIPT , NeurIPT [73 ], LUNA , LUNA [76 ] and BrainOmni and BrainOmni [53 ]. (6) Projection to a unified latent or source space.. (6) Projection to a unified latent or source space.

The most explicit form of channel unification maps heterogeneous channel sets into a fixed latent space before the main backbone. This can be achieved with learnable queries, crossattention, sensor encoders, retrieval-based spatial modules or channel encoders. The backbone then operates on a unified representation whose size is decoupled from the original number of electrodes. Representative models include LUNA [76 ], BrainOmni , BrainOmni [53 ], HEAR , HEAR [71 ], ALFEE , ALFEE [52 ] and BrainPro and BrainPro [67 ]..

Resampling and bandpass filtering . Resampling and filtering are widely adopted to standardize temporal resolution and suppress nuisance components in EEG signals. Figure 3 f summarizes the resampling choices across the surveyed studies. Specifically, 50.0% of the studies resample signals to 200 Hz, while 34.1% resample to 250 Hz or 256 Hz. Bandpass filtering is commonly applied to attenuate slow drifts and high-frequency noise, and notch filters at 50 or 60 Hz are frequently employed to reduce power-line interference. summarizes the resampling choices across the surveyed studies. Specifically, 50.0% of the studies resample signals to 200 Hz, while 34.1% resample to 250 Hz or 256 Hz. Bandpass filtering is commonly applied to attenuate slow drifts and high-frequency noise, and notch filters at 50 or 60 Hz are frequently employed to reduce power-line interference.

Normalization and marginal alignment . Below we describe several widely adopted normalization or data alignment approaches used in preprocessing.

(1) z-score normalization. z-score normalization rescales each channel to zero-mean and unit variance, ensuring comparable magnitude across channels. This technique is widely employed in the preprocessing stage of EEG FMs. For a trial X , the channel-wise statistics are defined as

$$
μ c = 1 T T t =1 X c,t , (9)
$$

$$
σ c = 1 T T t =1 (X c,t -μ c ) 2 + , ( 10
$$

$$
)
$$

and the normalized signal is given by

$$
G z (X ) c,t = X c,t -μ c σ c , ( 11
$$

$$
)
$$

where > 0 is a small constant for numerical stability. Depending on the protocol, the statistics can be computed per trial, per session or over the entire training set. Representative FMs that adopt z-score normalization include BrainBERT [29 ], Neuro-GPT , Neuro-GPT [35 ], Brant-X , Brant-X [40 ], EEGPT , EEGPT [42 ], BrainGPT , BrainGPT [43 ], LEAD , LEAD [47 ], ALFEE , ALFEE [52 ], BrainOmni , BrainOmni [53 ], UniMind , UniMind [57 ], Epilep-syFM , Epilep-syFM [65 ], BioCodec , BioCodec [70 ], REVE , REVE [74 ] and LUNA and LUNA [76 ]. (2) Common average reference (CAR). Another standard preprocessing technique is CAR, which suppresses common mode activity shared across all channels. Let 1 C ∈ R C denote an allones vector. CAR transforms X as follows:. (2) Common average reference (CAR). Another standard preprocessing technique is CAR, which suppresses common mode activity shared across all channels. Let 1 C ∈ R C denote an allones vector. CAR transforms X as follows:

$$
G car (X ) = X - 1 C 1 C 1 C X . ( 12
$$

$$
)
$$

The underlying assumption of CAR is that signals recorded at all electrodes contain a common noise component, such as reference electrode drift or environmental Natl Sci Rev, 2026, Vol. 13, nwag466

interference. By subtracting the instantaneous average across all electrodes from each individual electrode, CAR effectively attenuates this common mode component while preserving spatially localized neural activity. Representative FMs employing CAR include EEGPT [42 ], E3GT , E3GT [54 ], HEAR , HEAR [71 ] and mdJPT and mdJPT [75 ]. (3) Euclidean alignment (EA). EA . (3) Euclidean alignment (EA). EA [87 ,88 ] performs subject-wise or session-wise whitening to reduce covariance shifts and improve crosssubject consistency. Assume a subject contains n trials { X i } n i=1 , where each X i ∈ R C×T . EA first computes the mean covariance matrix as performs subject-wise or session-wise whitening to reduce covariance shifts and improve crosssubject consistency. Assume a subject contains n trials { X i } n i=1 , where each X i ∈ R C×T . EA first computes the mean covariance matrix as

$$
¯R = 1 n n i=1 X i X i , ( 13
$$

$$
)
$$

and then applies the whitening transforma-

$$
tion G ea (X i ) = ¯R -1 / 2 X i . (14)
$$

After this transformation, the mean covariance of the aligned trials becomes the identity matrix, thereby reducing discrepancies in second-order statistics across subjects. Representative FMs adopting EA include EEGPT [42 ] and MIRepNet and MIRepNet [61 ]. (4) Exponential moving average (EMA) normalization. To handle gradual drift in long recordings, some approaches adopt exponential moving average normalization, in which normalization statistics are updated sequentially. Let x t ∈ R C denote the multichannel sample at time t . EMA maintains exponentially decaying estimates of the first and second moments as follows:. (4) Exponential moving average (EMA) normalization. To handle gradual drift in long recordings, some approaches adopt exponential moving average normalization, in which normalization statistics are updated sequentially. Let x t ∈ R C denote the multichannel sample at time t . EMA maintains exponentially decaying estimates of the first and second moments as follows:

$$
m t = αm t -1 + (1 -α) x t , (15)
$$

$$
s t = αs t -1 + (1 -α) x t x t , (16)
$$

where α ∈ (0 , 1) is the decay factor and denotes the element-wise product. The variance estimate is given by v t = s tm t m t , and the normalized sample is computed as

$$
G ema (x) t = x t -m t √ v t + . ( 17
$$

$$
)
$$

EMA normalization is particularly suitable for online or streaming settings, as it does not require precomputed global statistics and can adapt to non-stationarities in the signal. A representative FM employing EMA normalization is FoME [41 ]. (5) Summary. z-score normalization, CAR and EMA normalization are widely adopted as generic preprocessing components, whereas EA provides an explicit mechanism to reduce session-level covariance shifts. In practice, G can be instantiated as a composition of these operations. For notational simplicity, we use the unified notation X = G(X ) to denote the preprocessed model input throughout the remainder of this section.. (5) Summary. z-score normalization, CAR and EMA normalization are widely adopted as generic preprocessing components, whereas EA provides an explicit mechanism to reduce session-level covariance shifts. In practice, G can be instantiated as a composition of these operations. For notational simplicity, we use the unified notation X = G(X ) to denote the preprocessed model input throughout the remainder of this section.

### Data augmentation .

Although data augmentation is widely adopted in supervised EEG learning, its role in EEG FM pre-training remains relatively under-explored. Among the surveyed models, only a few explicitly incorporate augmentation-like mechanisms. Specifically, BIOT [31 ], LEAD , LEAD [47 ] and CoMET and CoMET [64 ] adopt contrastive learning with perturbed views; PS-GFM adopt contrastive learning with perturbed views; PS-GFM [62 ] enlarges the effective pre-training corpus through overlapping temporal windows; Uni-NTFM enlarges the effective pre-training corpus through overlapping temporal windows; Uni-NTFM [68 ] applies signal-level perturbations including Gaussian noise, channel dropout and temporal shifts; and REVE applies signal-level perturbations including Gaussian noise, channel dropout and temporal shifts; and REVE [74 ] injects Gaussian noise into electrode coordinates to improve robustness against spatial variability. These observations indicate that augmentation strategies for EEG FMs remain sparse and heterogeneous, and that the systematic design of physiologically grounded augmentation policies constitutes a promising direction for future research. Such policies could leverage neurophysiological priors specific to EEG signals, including oscillatory structure, spatial topography and inter-trial variability, to introduce meaningful invariances while preserving task-relevant information. injects Gaussian noise into electrode coordinates to improve robustness against spatial variability. These observations indicate that augmentation strategies for EEG FMs remain sparse and heterogeneous, and that the systematic design of physiologically grounded augmentation policies constitutes a promising direction for future research. Such policies could leverage neurophysiological priors specific to EEG signals, including oscillatory structure, spatial topography and inter-trial variability, to introduce meaningful invariances while preserving task-relevant information.

### Model pre-training

Most EEG FMs are pre-trained with selfsupervised objectives that remove or corrupt part of the input and require the model to recover the masked information. [Section A1](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) of the Supplementary data summarizes the pre-training strategies of 55 FMs, and Fig. of the Supplementary data summarizes the pre-training strategies of 55 FMs, and Fig. 3 highlights eight empirical trends across these models. Several insights can be drawn from this analysis. First, a Transformer-based backbone is adopted by ∼83 . 6% of the models. Second, masked reconstruction constitutes the dominant pre-training paradigm; among the masking strategies, random masking is the most prevalent, accounting for ∼71 . 7% , while causal masking and mixed masking together occupy a smaller portion. Third, regarding the reconstruction target, raw-signal reconstruction is the most frequent strategy, accounting for ∼25 . 5% , while token reconstruction and hybrid approaches combining raw and token reconstruction together constitute a comparable fraction. Codebook-based and frequency-domain Natl Sci Rev, 2026, Vol. 13, nwag466 objectives appear less frequently as standalone targets, but are often employed as auxiliary supervision in multi-target designs. Based on these observations, we organize the mainstream pretraining strategies into five categories: masked reconstruction of raw signals, masked reconstruction of embedded tokens, frequency-domain reconstruction, codebook-based objectives and autoregressive pre-training. highlights eight empirical trends across these models. Several insights can be drawn from this analysis. First, a Transformer-based backbone is adopted by ∼83 . 6% of the models. Second, masked reconstruction constitutes the dominant pre-training paradigm; among the masking strategies, random masking is the most prevalent, accounting for ∼71 . 7% , while causal masking and mixed masking together occupy a smaller portion. Third, regarding the reconstruction target, raw-signal reconstruction is the most frequent strategy, accounting for ∼25 . 5% , while token reconstruction and hybrid approaches combining raw and token reconstruction together constitute a comparable fraction. Codebook-based and frequency-domain Natl Sci Rev, 2026, Vol. 13, nwag466 objectives appear less frequently as standalone targets, but are often employed as auxiliary supervision in multi-target designs. Based on these observations, we organize the mainstream pretraining strategies into five categories: masked reconstruction of raw signals, masked reconstruction of embedded tokens, frequency-domain reconstruction, codebook-based objectives and autoregressive pre-training.

Given a raw EEG trial X ∈ R C×T , we denote the model input after preprocessing by X = G(X ) . Since EEG is typically sampled at a high temporal resolution, most EEG FMs further aggregate time steps into patches to reduce the sequence length and capture local temporal structure. Let the patch length be M and the stride be S, with overlap O = M -S. We segment X along the temporal axis into N p patches, where

$$
N p = T -M S + 1 , ( 18
$$

$$
)
$$

and denote the resulting patch tensor by

$$
P = S ( X ) ∈ R N p ×C×M , ( 19
$$

$$
)
$$

where S denotes the patching operator. The k th patch of channel c is denoted by p k,c ∈ R M . For notational clarity, the superscripts used in [Section A1](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) of the Supplementary data indicate the target space: raw signals (rs), embedded tokens (et or emb), spectrograms (spec), spectral amplitude (sa), band power (bp), codebook indices (ci), denoised raw signals (nrs), and diffusion velocity ( v). of the Supplementary data indicate the target space: raw signals (rs), embedded tokens (et or emb), spectrograms (spec), spectral amplitude (sa), band power (bp), codebook indices (ci), denoised raw signals (nrs), and diffusion velocity ( v).

### Masked reconstruction of raw signals.

Raw signal reconstruction is the most prevalent pre-training strategy, employed by representative models such as Brant [32 ], FoME , FoME [41 ], CBraMod , CBraMod [45 ], CS-Brain , CS-Brain [58 ], EEGMamba , EEGMamba [60 ], BrainPro , BrainPro [67 ], REVE , REVE [74 ] and EEG-X and EEG-X [78 ]. In this strategy, masking is applied directly to the patched raw signal, P msk = M x (P ) , (20) and the encoder consumes the masked patches. The model is trained to reconstruct the original patches using the mean squared error (MSE) loss:. In this strategy, masking is applied directly to the patched raw signal, P msk = M x (P ) , (20) and the encoder consumes the masked patches. The model is trained to reconstruct the original patches using the mean squared error (MSE) loss:

$$
X = D φ E θ (P msk ) , ( 21
$$

$$
)
$$

$$
L rs mse = X -X 2 2 . ( 22
$$

$$
)
$$

This approach directly constrains the encoder to preserve the waveform structure and the crosschannel dependencies that are critical for eventrelated components and oscillatory bursts. However, non-invasive EEG typically exhibits a low signal-to-noise ratio and contains substantial nuisance variability arising from artifacts, impedance fluctuations and background activity. When the pre-training target is the waveform itself, a model with sufficient capacity may expend representational power on reconstructing idiosyncratic noise patterns that are not predictive for downstream tasks.

To mitigate this issue, several models replace or augment the L rs mse with more robust variants. For example, FEMBA employs the smooth ℓ 1 loss L rs s-l1 , BrainPro uses a weighted variant L rs wmse together with a decomposition loss L dec and REVE incorporates an auxiliary loss L aux . EEG-X further emphasizes denoising by reconstructing noise-removed signals via L nrs mse and incorporates teacher-student distillation L tea -stu kd , which aligns with the practical need to suppress artifacts rather than reproduce them. Denoising variants like EEG-X replace the noisy target p k,c with a cleaned or artifact-suppressed target p den k,c :

$$
L nrs mse = 1 | | (k,c) ∈ p k,c -p den k,c 2 2 . ( 23
$$

$$
)
$$

These robust and denoising variants are particularly relevant for non-invasive EEG, where direct waveform regression may encourage the model to reproduce artifacts and recording-specific noise rather than task-relevant neural activity. In summary, raw-signal reconstruction serves as a strong baseline when the data quality is controlled and the masking is sufficiently challenging, but it may benefit from explicit regularization that discourages the memorization of noise.

### Masked reconstruction of embedded tokens.

Instead of reconstructing waveforms, another group of EEG FMs reconstructs latent representations produced by a tokenizer, convolutional embedder or patch embedding module. This strategy is adopted by BENDR [28 ], BIOT , BIOT [31 ], GEFM , GEFM [44 ], CERe-BrO , CERe-BrO [46 ], LCM , LCM [49 ], LUNA , LUNA [76 ], ELASTIQ , ELASTIQ [69 ], MIRepNet , MIRepNet [61 ] and EEGMoE and EEGMoE [81 ]..

For token-based pre-training, each patch is first mapped to an embedding through a tokenizer:

$$
Z = T ψ (P ) , Z ∈ R N p ×d , ( 24
$$

$$
)
$$

where d denotes the embedding dimension. Masking is then applied in the token space:

$$
Z msk = M z (Z ) . ( 25
$$

$$
)
$$

Natl Sci Rev, 2026, Vol. 13, nwag466

The model learns to predict the original token embeddings:

$$
Z = D φ E θ (Z msk ) , L et mse = Z -Z 2 2 . ( 26
$$

$$
)
$$

This embedded-token reconstruction loss, denoted as L et mse or L emb mse in [Section A1](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) of the Supplementary data, is used by CEReBrO of the Supplementary data, is used by CEReBrO [46 ] for masked token reconstruction, by LCM for masked token reconstruction, by LCM [49 ] as a reconstruction term combined with contrastive learning and by MIRepNet as a reconstruction term combined with contrastive learning and by MIRepNet [61 ] as part of its hybrid pre-training objective together with a supervised MI classification loss. EEGMoE as part of its hybrid pre-training objective together with a supervised MI classification loss. EEGMoE [81 ] adopts an ℓ 1 variant, denoted as L et ℓ 1 , to learn domaindecoupled token representations with additional mixture-of-experts (MoE) regularization. adopts an ℓ 1 variant, denoted as L et ℓ 1 , to learn domaindecoupled token representations with additional mixture-of-experts (MoE) regularization.

Compared to raw signal reconstruction, tokenlevel objectives aim to reduce sensitivity to amplitude scaling and local waveform noise, as the tokenizer compresses the input into a representation that can be designed to emphasize spatio-temporal structure. This design often improves optimization stability for large encoders and naturally supports patch-based processing, which is consistent with the high prevalence of patching observed in Fig. 3 . .

Contrastive learning constitutes a complementary latent-space objective, in which a representation is contrasted against semantically related and unrelated counterparts, which is used by BENDR [28 ], BIOT , BIOT [31 ], GEFM , GEFM [44 ], LCM , LCM [49 ], Brant-X , Brant-X [40 ], LEAD , LEAD [47 ], MBrain , MBrain [30 ] and CoMET and CoMET [64 ]. Given an anchor representation h i , a positive representation h + i , a set of negatives N i , a similarity function sim (•, •) and a temperature τ , a generic InfoNCE-style loss is. Given an anchor representation h i , a positive representation h + i , a set of negatives N i , a similarity function sim (•, •) and a temperature τ , a generic InfoNCE-style loss is

$$
s + i = sim (h i , h + i ) τ , s - i j = sim (h i , h j ) τ . ( 27
$$

$$
)
$$

$$
L cl = - 1 B B i=1 log exp (s + i ) exp (s + i ) + h j ∈Ni exp (s - i j ) . ( 28
$$

$$
)
$$

The construction of positive-negative pairs varies considerably across models. BENDR and GEFM apply contrastive prediction over latent EEG tokens, denoted L et cl ; BIOT contrasts channel-wise biosignal tokens; and CoMET augments masked reconstruction with a global contrastive term L glob cl to reinforce global discriminative structure. Brant-X performs two-level contrastive alignment, denoted L coarse cl and L fine cl , to align EEG with auxiliary physiological signals at different semantic scales, whereas MBrain com-bines multi-channel contrastive predictive coding with time-shift prediction to capture spatial and temporal dependencies. LEAD employs contrastive pre-training to learn EEG representations relevant to Alzheimer's disease (AD).

Compared with raw-signal reconstruction, latent-token reconstruction and contrastive learning reduce direct dependence on local waveform amplitude and can improve robustness to nuisance variability. However, their effectiveness depends strongly on the tokenizer, augmentation scheme and positive-negative pair construction. If the tokenizer is too shallow, the latent reconstruction target may remain close to waveform regression; if it is too coarse, transient or task-relevant EEG patterns may be discarded.

Several models address this tension by combining token-level objectives with auxiliary terms. CEReBrO incorporates L aux to enrich the learning signal. LCM combines contrastive learning L emb cl with a weighted reconstruction term λL et mse . MIRepNet integrates L et mse with a classification loss L cls to bias the representation toward discriminative structure relevant to its target paradigm. These examples suggest that token reconstruction often benefits from complementary objectives that encourage global semantic learning rather than purely local fidelity.

### Frequency-domain reconstruction.

Frequencydomain objectives supervise EEG FMs with spectral targets rather than, or in addition to, time-domain waveforms. This strategy is used by BrainBERT and BrainWave for spectrogram or time-frequency reconstruction, Mentality for joint raw-signal and spectrogram reconstruction, EEGFormer for spectral-amplitude reconstruction, Uni-NTFM for frequency/band-power supervision, Gram for spectral mimic learning with codebook classification, E3GT and PSGFM for spectrogram-derived pseudo-label prediction, HEAR for codebook-embedding and frequency reconstruction, BioCodec for STFT-based codec reconstruction and Brain-OF for joint raw-signal and spectral-amplitude reconstruction.

Let F r denote a spectral transform and

$$
S r = F r (P ) ( 29
$$

$$
)
$$

be the spectral target of EEG patches P , where r denotes the target type. For regression-based spectral supervision, the generic masked spectral reconstruction loss is

$$
L r mse = 1 | | (k,c) ∈ S r k,c -S r k,c 2 2 , r ∈ {spec , sa , bp , freq } . ( 30
$$

$$
)
$$

Natl Sci Rev, 2026, Vol. 13, nwag466

Here, L E3GT and PSGFM follow a HuBERT-style design, where spectrogram-derived k -means labels are treated as prediction targets. If q k,c denotes the spectral k-means label of patch (k, c) and π k,c denotes the predicted categorical distribution, the corresponding loss is

$$
L skl cls = - 1 | | (k,c) ∈ log π k,c,q k,c , ( 31
$$

$$
)
$$

where

$$
L
$$

skl cls refers to spectral pseudo-label classification, as used by E3GT and PSGFM. Several models combine spectral supervision with other reconstruction or auxiliary terms. EEGFormer combines spectral-amplitude reconstruction with codebook-embedding reconstruction, denoted as L sa mse + L cbe mse . Gram combines spectral-amplitude mimic learning with codebook-index classification, denoted as L sa mse + L ci cls . HEAR combines codebookembedding reconstruction and frequency-domain reconstruction, denoted as L ce mse + L freq mse , where the superscript ce refers to codebook embedding rather than cross-entropy. BioCodec combines a Huber-style raw-signal reconstruction term with multi-scale STFT losses and an auxiliary codec regularizer, summarized as L rs huber + L st ft ℓ 1 + L st ft ℓ 2 + L aux . SAMBA combines time-domain and frequency-domain reconstruction, denoted as L os mae + L freq mse . ALFEE combines raw-signal reconstruction, power spectral density (PSD)-enhanced reconstruction and downstream-task prediction, denoted as L rs mse + L rs ⊕ PSD mse + L dt cls . These designs indicate that frequency-domain supervision is usually used to emphasize rhythmic EEG structure, while time-domain or auxiliary losses are often retained to preserve waveform fidelity and task-relevant information.

Codebook-based objectives. Codebook-based pretraining discretizes continuous EEG representations into neural tokens, which can then be predicted as code indices or reconstructed as codebook embeddings. This strategy is adopted by LaBraM [33 ], BrainOmni , BrainOmni [53 ], Code-Brain , Code-Brain [55 ], EpilepsyFM , EpilepsyFM [65 ], NeuroRVQ , NeuroRVQ [72 ], NeuroLM , NeuroLM [39 ] and THD-BAR and THD-BAR [77 ]..

Let a quantizer map embeddings to discrete indices:

$$
I = Q (Z ) , I ∈ { 1 , 2 , . . . , K} L , ( 32
$$

$$
)
$$

where K denotes the codebook size and L denotes the sequence length. For masked code prediction, the model estimates a categorical distribution P ∈ [0 , 1] L×K over the codebook and minimizes the cross-entropy loss:

$$
L ci cls = L ℓ =1 L ce I ℓ , P ℓ . ( 33
$$

$$
)
$$

Autoregressive index modeling employs negative log-likelihood objectives such as L ci nll , which is adopted by NeuroLM and THD-BAR. An alternative branch aligns predicted embeddings with codebook embeddings, represented by L cbe mse or related terms, as employed by HEAR [71 ]..

The advantage of codebook-based objectives is that discretization provides a compact symbolic representation of EEG, which can reduce the influence of low-level waveform noise and enable large-scale sequence modeling. It also facilitates causal generation and prompt-style adaptation when combined with decoder-only architectures. However, codebook learning introduces additional design choices, including codebook size, commitment regularization, residual quantization depth and update schedules. If these factors are not carefully controlled, the learned codebook may collapse or show imbalanced usage, thereby weakening the learned representations.

Autoregressive pre-training. Autoregressive pretraining imposes a causal factorization over an ordered EEG token sequence. It is used by Neuro-GPT [35 ], BrainGPT , BrainGPT [43 ], NeuroLM , NeuroLM [39 ] and THD-BAR and THD-BAR [77 ]. Given an ordered token sequence u 1: L , where u ℓ can represent an EEG chunk, an embedded token or a codebook index, the generic autoregressive loss is. Given an ordered token sequence u 1: L , where u ℓ can represent an EEG chunk, an embedded token or a codebook index, the generic autoregressive loss is

$$
L ar = - L ℓ =1 log p ( u ℓ | u 1: ℓ -1 ) . ( 34
$$

$$
)
$$

For continuous EEG tokens, as in Neuro-GPT and BrainGPT, this objective is typically implemented through regression or next-token prediction over EEG chunks or embeddings. For discrete neural codes, as in NeuroLM, Equation ( 34 ) corresponds to the negative log-likelihood objective L ci nll . Autoregressive modeling is attractive because it aligns naturally with decoder-only Transformer architectures and supports sequence continuation, generative modeling and prompt-based adaptation; it also provides a principled means of modeling temporal dependencies in EEG. Nevertheless, Natl Sci Rev, 2026, Vol. 13, nwag466 causal objectives can be more difficult to optimize than bidirectional masked reconstruction, particularly when the EEG tokens are high-dimensional or when their ordering does not faithfully reflect the underlying neurophysiological structure. A purely temporal ordering may further bias the model toward local continuity rather than taskrelevant global structure, whereas topology-aware designs, exemplified by THD-BAR, instead seek to jointly capture spatial hierarchy and temporal evolution. corresponds to the negative log-likelihood objective L ci nll . Autoregressive modeling is attractive because it aligns naturally with decoder-only Transformer architectures and supports sequence continuation, generative modeling and prompt-based adaptation; it also provides a principled means of modeling temporal dependencies in EEG. Nevertheless, Natl Sci Rev, 2026, Vol. 13, nwag466 causal objectives can be more difficult to optimize than bidirectional masked reconstruction, particularly when the EEG tokens are high-dimensional or when their ordering does not faithfully reflect the underlying neurophysiological structure. A purely temporal ordering may further bias the model toward local continuity rather than taskrelevant global structure, whereas topology-aware designs, exemplified by THD-BAR, instead seek to jointly capture spatial hierarchy and temporal evolution.

Hybrid objectives and practical selection. Several models adopt hybrid designs that combine two or more complementary targets. Examples include Mentality, which combines L rs mse and L spec mse ; EEGPT [42 ], which combines L rs mse with an embedding reconstruction term L emb mse ; DMAE-EEG , which combines L rs mse with an embedding reconstruction term L emb mse ; DMAE-EEG [59 ], which combines L rs mse and L et mse ; and SAMBA , which combines L rs mse and L et mse ; and SAMBA [79 ], which combines time-domain and frequency-domain reconstruction. These hybrid formulations should be interpreted as deliberate design choices to constrain the representation from complementary perspectives, rather than an indiscriminate aggregation of all available losses., which combines time-domain and frequency-domain reconstruction. These hybrid formulations should be interpreted as deliberate design choices to constrain the representation from complementary perspectives, rather than an indiscriminate aggregation of all available losses.

In practice, the choice of pre-training objective should be guided by the intended deployment setting. When robustness to cross-dataset heterogeneity and low signal-to-noise ratio is critical, token-level or codebook-based objectives can provide stronger invariance than direct waveform regression. When rhythmic neural activity is central to the downstream task, frequency-domain supervision can be beneficial, especially when combined with a time-domain constraint. When causal generation, prompt-based adaptation or LLM-style modeling is desired, autoregressive objectives become a natural choice, but require careful tokenization and ordering design.

### Summary.

Existing EEG FMs largely adhere to a masked prediction paradigm, but differ substantially in their target space and implied inductive biases. [Table](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) S2 summarizes these design choices through the reconstruction objective and loss function columns, encompassing L rs mse and its robust variants, L et mse and L et cl , spectral losses such as L spec mse and L sa mse , codebook index losses such as L ci cls and L ci nll , as well as additional auxiliary terms that refine the learning signal. This taxonomy provides a consistent framework for comparing pretraining strategies under heterogeneous EEG settings and clarifies why different approaches may be preferable for specific BCI paradigms and deployment constraints. Detailed experimental analysis is presented in the following section. summarizes these design choices through the reconstruction objective and loss function columns, encompassing L rs mse and its robust variants, L et mse and L et cl , spectral losses such as L spec mse and L sa mse , codebook index losses such as L ci cls and L ci nll , as well as additional auxiliary terms that refine the learning signal. This taxonomy provides a consistent framework for comparing pretraining strategies under heterogeneous EEG settings and clarifies why different approaches may be preferable for specific BCI paradigms and deployment constraints. Detailed experimental analysis is presented in the following section.

### Downstream generalization

After pre-training on large-scale EEG corpora, downstream evaluation is required to assess whether the learned representations transfer effectively to practical BCI tasks. Figure 3 j summarizes the most frequently used downstream datasets. These datasets span multiple representative paradigms. For example, TUAB, TUEV and CHB-MIT are clinical EEG datasets; BCIC-IV-2A and PhysioNetMI are MI datasets; FACED, SEED and SEED-V are emotion recognition datasets; and Sleep-EDF is a sleep-related dataset. This distribution indicates that downstream evaluation in existing work is largely concentrated on clinical applications, MI, affective decoding and sleep analysis. summarizes the most frequently used downstream datasets. These datasets span multiple representative paradigms. For example, TUAB, TUEV and CHB-MIT are clinical EEG datasets; BCIC-IV-2A and PhysioNetMI are MI datasets; FACED, SEED and SEED-V are emotion recognition datasets; and Sleep-EDF is a sleep-related dataset. This distribution indicates that downstream evaluation in existing work is largely concentrated on clinical applications, MI, affective decoding and sleep analysis.

Following the problem definition, each downstream task τ j is associated with a dataset D ( j) task , which is partitioned into a fine-tuning set D ( j) ft and a held-out test set D ( j) te . Given a pre-trained model f , task-specific fine-tuning estimates

$$
j = arg min (X,y) ∈D ( j) ft L ( j) cls y, f (X ) , (35)
$$

where

$$
L ( j)
$$

cls denotes a supervised loss for task τ j . The fine-tuned model f j is then evaluated on the held-out test set. Taking classification accuracy as an example, the evaluation is formulated as follows:

Natl Sci Rev, 2026, Vol. 13, nwag466 data-limited calibration regimes under consistent protocols. Section Benchmark of EEG FMs presents our benchmark design, which is constructed to address these complementary requirements.

### BENCHMARK OF EEG FM S

This section presents a comprehensive benchmark for EEG FMs. We evaluate 12 open-source FMs and 8 specialist baselines, including conventional machine learning and deep learning methods, on 13 datasets spanning 9 representative BCI paradigms. To assess model generalization under realistic deployment constraints, we design a set of comprehensive and fair evaluation scenarios. An overview of the datasets and evaluation scenarios is illustrated in Fig. 2 . .

### Datasets

Figure 3 j summarizes the downstream datasets most frequently adopted in prior studies, where clinical EEG, MI, emotion recognition and sleep staging emerge as the dominant evaluation paradigms. However, this concentration on a limited set of paradigms may not fully reflect the generalization capability of FMs across diverse BCI applications. To address this limitation, we selected 13 datasets spanning 9 BCI paradigms for downstream evaluation, providing broader coverage of representative BCI scenarios. Specifically, the selected datasets include BNCI2014001 [89 ], BNCI2014004 , BNCI2014004 [90 ], BNCI2015001 , BNCI2015001 [91 ], BNCI2014009 , BNCI2014009 [92 ], BNCI2014008 , BNCI2014008 [92 ], CHB-MIT , CHB-MIT [93 ], TUAB , TUAB [94 ], Sleep-EDFx , Sleep-EDFx [95 ], SEED , SEED [96 ], Nakanishi2015 , Nakanishi2015 [97 ], EEGMat , EEGMat [98 ], Things-EEG2 , Things-EEG2 [99 ] and SEED-VIG and SEED-VIG [100 ]. For paradigms with widespread practical applications, such as MI, P300, and clinical diagnosis, we included two to three datasets to ensure comprehensive evaluation. The dataset characteristics are summarized in . For paradigms with widespread practical applications, such as MI, P300, and clinical diagnosis, we included two to three datasets to ensure comprehensive evaluation. The dataset characteristics are summarized in [Section A3](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data)..

### Evaluation scenarios

Most existing EEG FM studies evaluated downstream transfer under a LOSO scenario or subject-disjoint splits into training, validation, and test sets. While this setting is widely adopted, it remains unclear whether it provides a comprehensive assessment of FM generalization and whether it aligns with practical deployment requirements.

### LOSO scenario

The LOSO scenario evaluates cross-subject generalization within the same task and headset con-figuration. Concretely, a model is fine-tuned using labeled data from a subset of subjects recorded with the same EEG device and paradigm, and is subsequently evaluated on held-out subjects. The primary advantage of LOSO is that the target subject is evaluated in a zero-calibration manner, as no labeled data from the test subject are used during fine-tuning. However, LOSO has two important limitations. First, it typically requires a substantial amount of labeled data from multiple subjects, which increases the fine-tuning cost. Second, it implicitly assumes the availability of a corpus collected with the same device configuration and task as the target deployment setting, which may not hold in practice, particularly for new devices or customized paradigms.

In our benchmark, LOSO fine-tuning followed the common practice of using all available trials from the fine-tuning subjects for most datasets. However, for the MI and P300 datasets (BNCI2014001, BNCI2014004, BNCI2015001, BNCI2014009 and BNCI2014008), we used only a single session from each subject for fine-tuning. For CHB-MIT, we used the ictal segments together with the 10-minute pre-ictal segments of each seizure for model adaptation and evaluation. For TUAB, we used the first 3 min of each recording as input segments. For Things-EEG2, we used 3 out of 10 images per class. For Sleep-EDFx and TUAB, which contain a large number of subjects, we adopted a 10-fold subject split, where subjects were evenly partitioned into 10 folds for cross-validation.

### Within-subject few-shot scenario

To better reflect deployment settings where only limited calibration data are available for a new user, we designed a within-subject few-shot evaluation protocol. In this setting, the model was fine-tuned using a small labeled subset from the target subject and evaluated on the remaining data of the same subject. The within-subject scenario offers two advantages. First, it substantially reduces the amount of fine-tuning data and lowers the adaptation cost. Second, it does not require an external training corpus that matches the target device and paradigm, thereby supporting rapid personalization for new devices, tasks and users. The primary limitation is that it requires collecting labeled calibration data from the target user during deployment, which may be inconvenient in certain applications.

The fine-tuning ratio adopted for each dataset is determined by dataset-specific constraints, including the total number of trials available per subject, the trial length and the class distribution of the paradigm. Detailed protocols are summarized in Table S12..

Specifically, for the MI datasets (BNCI2014001, BNCI2014004 and BNCI2015001), we finetuned using 30% of one session from the target subject, with < 30 trials per class. For P300 datasets, we fine-tuned using 10% of one session for BNCI2014009 and 5% of one session for BNCI2014008. For CHB-MIT, we fine-tuned using the first seizure's ictal segments from the target subject together with its 10-minute preictal segment, and evaluated on the remaining seizures' ictal segments with their corresponding pre-ictal segments. For Sleep-EDFx, we used 10% of the target subject's data for fine-tuning. For SEED, we used one video per class for fine-tuning. For Nakanishi2015 and EEGMat, we fine-tuned using 80% and 60% of the target subject's data, respectively. For Things-EEG2, we used 3 out of 10 images per class for each subject. For SEED-VIG, we fine-tuned using 10% of the data from a single subject. We did not include a within-subject few-shot setting for TUAB, as each subject is associated with a single diagnostic label (normal or abnormal).

### Fine-tuning strategies

For both LOSO and within-subject few-shot scenarios, we compared two fine-tuning strategies to assess the quality of pre-trained representations. The first strategy, full-parameter fine-tuning, updated all model parameters during fine-tuning, allowing the entire network to be optimized for the downstream task. The second strategy, linear probing, froze the pre-trained encoder and trained only the classification head, which directly evaluated the transferability of the learned representations without task-specific feature adaptation. By comparing these two strategies, we aimed to disentangle the contributions of pre-trained representations from those of end-to-end fine-tuning.

### Summary

The LOSO and within-subject few-shot protocols evaluate complementary aspects of generalization. LOSO measures cross-subject transfer under a fixed paradigm and device configuration without test-subject calibration, whereas within-subject few-shot evaluates rapid personalization with limited calibration data. Furthermore, the comparison between full-parameter fine-tuning and linear probing provides insights into the quality and transferability of pre-trained representations. By reporting results under both scenarios with both fine-tuning strategies, our benchmark provides a more comprehensive assessment of EEG FM generalization and better reflects practical deployment constraints.

### Evaluated approaches

In this benchmark, we compared traditional machine learning baselines, 7 deep learning models (including 4 CNN-based and 3 Transformer-based architectures) and 12 EEG FMs. The following provides a detailed description of each category.

### Traditional machine learning baselines

For each dataset, we selected a paradigm-specific traditional machine learning algorithm as the baseline, which remains competitive against deep learning methods in the respective domain. CSP+LDA (linear discriminant analysis) [101 ] was used for BNCI2014001, BNCI2014004, BNCI2015001, TUAB, SEED and EEGMat. xDAWN+LDA was used for BNCI2014001, BNCI2014004, BNCI2015001, TUAB, SEED and EEGMat. xDAWN+LDA [102 ] was employed for the P300 datasets BNCI2014009 and BNCI2014008. PSD+SVM (PSD features and Support Vector Machine classifier) was employed for the P300 datasets BNCI2014009 and BNCI2014008. PSD+SVM (PSD features and Support Vector Machine classifier) [103 ] was used for CHB-MIT. PSD+LDA was used for CHB-MIT. PSD+LDA [104 ] was applied to Sleep-EDFx. TRCA (task-related component analysis) was applied to Sleep-EDFx. TRCA (task-related component analysis) [105 ] was used for Nakanishi2015. PSD+Ridge (ridge regression) was used for Nakanishi2015. PSD+Ridge (ridge regression) [106 ] was employed for SEED-VIG. was employed for SEED-VIG.

### Deep learning baselines

We evaluated seven task-specific deep learning models trained from scratch. For CNN-based architectures, we included EEGNet [11 ], Shal-lowConvNet , Shal-lowConvNet [10 ], LMDA-Net , LMDA-Net [107 ] and TSception and TSception [108 ]. For Transformer-based architectures, we included CNN-Transformer . For Transformer-based architectures, we included CNN-Transformer [109 ], Deformer , Deformer [110 ] and Conformer and Conformer [14 ]..

These models are widely adopted in EEG decoding and serve as strong baselines for comparison with FMs. We selected general-purpose models that are applicable across paradigms, rather than algorithms designed around the neurophysiological principles of a specific paradigm. Consequently, the chosen baselines are competitive but not necessarily the state-of-the-art for every individual paradigm. Our aim is to contrast EEG FMs against strong, representative task-specific models, rather than to quantify the full gap between FMs and the best-performing specialized method for each task.

### EEG FMs

We evaluated all EEG FMs with publicly available code and pre-trained weights, including BENDR [28 ], BIOT , BIOT [31 ], LaBraM , LaBraM [33 ], Neuro-GPT , Neuro-GPT [35 ], EEGPT , EEGPT [42 ], CBraMod , CBraMod [45 ], TFM , TFM [50 ], BrainOmni , BrainOmni [53 ], EEGMamba , EEGMamba [60 ], MIRepNet , MIRepNet [61 ], SingLEM , SingLEM [66 ] and LUNA and LUNA [76 ]..

### Natl Sci Rev, 2026, Vol. 13, nwag466

Among these, MIRepNet is a paradigm-specific FM designed exclusively for MI tasks, while the remaining 11 models are general-purpose EEG FMs intended to support multiple BCI paradigms.

### Main results

We performed all benchmarking experiments on 24 NVIDIA A800 GPUs and 8 NVIDIA A100 GPUs. All results are averaged over three random seeds, and we reported the performance on the test set at the final epoch of fine-tuning. For fair comparison, the fine-tuning hyperparameters of each model were individually tuned rather than fixed to a single shared configuration.

For evaluation metrics, we reported balanced classification accuracy (BCA) as the primary metric for all classification tasks, two-way accuracy for the Things-EEG2 dataset and root mean squared error (RMSE) for the SEED-VIG regression task. Several settings specific to individual models and datasets are also noted here. BrainOmni was excluded from the CHB-MIT and Sleep-EDFx datasets, as its implementation does not support the bi-polar montage used in these datasets. In addition, BIOT includes three variants, BIOT-1D, BIOT-2D and BIOT-6D, pre-trained on one, two and six datasets, respectively. We reported results for BIOT-6D, the variant trained on the largest data scale, in the main tables, while results for BIOT-1D and BIOT-2D are provided in [Section A4](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) of the Supplementary data. The main results are summarized in Tables of the Supplementary data. The main results are summarized in Tables 2 and and 3 , and comprehensive per-subject results are provided in , and comprehensive per-subject results are provided in [Section A4](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) of the Supplementary data. of the Supplementary data.

The detailed ranking results are provided in [Tables](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) S49 and and S50[. To assess the potential in- fluence of pre-training-downstream data overlap on these rankings, we further reported a leakage- aware ranking in Table](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) S51. Specifically, for each FM, we excluded downstream datasets utilized in its pre-training corpus (marked in Tables . Specifically, for each FM, we excluded downstream datasets utilized in its pre-training corpus (marked in Tables 2 and and 3 ) before computing its average rank, yielding a more conservative estimate of generalization to unseen downstream distributions. The leakage-aware ranking preserves the relative ordering of the top-ranked models, with CBraMod and Neuro-GPT retaining their positions among the top FMs. This suggests that the main findings reported in this section are not primarily driven by such overlap. ) before computing its average rank, yielding a more conservative estimate of generalization to unseen downstream distributions. The leakage-aware ranking preserves the relative ordering of the top-ranked models, with CBraMod and Neuro-GPT retaining their positions among the top FMs. This suggests that the main findings reported in this section are not primarily driven by such overlap.

### Can FMs learn generalized representations?

Tables 2 and 3 present the performance of 12 EEG FMs across 13 downstream datasets. A notable observation is that head-only fine-tuning (linear probing) consistently yielded inferior, and in many cases substantially lower, performance compared to full-parameter fine-tuning for most FMs. This finding suggested that adapting FMs to diverse downstream tasks cannot rely solely on features extracted by pre-trained encoders; task-specific fine-tuning of the encoder parameters remains essential. While several models such as EEGPT exhibited superior head-only performance relative to full fine-tuning, neither adaptation strategy achieved consistently strong results across the benchmark.

EEG FMs also exhibited considerable variability in their task-specific performance. For instance, CBraMod demonstrated competitive results across most tasks, achieving first and second place on the SEED dataset under LOSO and few-shot scenarios, respectively. However, it yielded the highest RMSE among all evaluated methods on SEED-VIG in the LOSO scenario. Similarly, LUNA attained state-of-the-art performance on TUAB but failed to generalize effectively to paradigms beyond clinical applications, a limitation likely attributable to its pre-training exclusively on TUEG and Siena datasets.

An encouraging finding emerged from the Nakanishi2015 dataset, an SSVEP paradigm with extremely limited fine-tuning data (12 trials per class). Despite this constraint, several FMs, including BENDR, EEGPT and Neuro-GPT, achieved strong performance. Since the SSVEP paradigm relies on decoding neural responses to target stimuli flickering at distinct frequencies, the resulting signals exhibit pronounced periodicity and temporal structure. Consequently, the masked reconstruction objectives employed during pretraining may endow these models with enhanced capability to capture temporal dynamics of EEG signals.

To qualitatively examine the separability of the learned representations, we visualized the feature embeddings using t -distributed stochastic neighbor embedding ( t -SNE). We considered three representative datasets, SEED, TUAB and BNCI2014008, corresponding to emotion recognition, clinical abnormality detection and ERP/RSVP decoding, respectively. For compactness, Figure 4 presents a representative subset, namely four top-performing specialist models (EEGNet, Conformer, ShallowConv and Deformer) and three EEG FMs (CBraMod, Neuro-GPT and LaBraM) on SEED and TUAB, with both full-parameter fine-tuning and linear probing shown for each FM. The complete visualizations are provided in presents a representative subset, namely four top-performing specialist models (EEGNet, Conformer, ShallowConv and Deformer) and three EEG FMs (CBraMod, Neuro-GPT and LaBraM) on SEED and TUAB, with both full-parameter fine-tuning and linear probing shown for each FM. The complete visualizations are provided in [Section A5](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) of the Supplementary data. Full-parameter fine-tuning generally yields more discriminative structures than linear probing, with clearer between-class separation and more compact within-class clusters. This qualitative evidence is consistent with our quantitative results, indicating that the frozen representations of current EEG FMs are not always sufficiently separable for downstream decoding. of the Supplementary data. Full-parameter fine-tuning generally yields more discriminative structures than linear probing, with clearer between-class separation and more compact within-class clusters. This qualitative evidence is consistent with our quantitative results, indicating that the frozen representations of current EEG FMs are not always sufficiently separable for downstream decoding.

We further conducted a scenario-level paired Wilcoxon signed-rank analysis to quantify whether full-parameter adaptation consistently improves over linear probing, with detailed results reported in [Table](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) S55. The results show that full fine-tuning provides a statistically significant advantage for the majority of EEG FMs. Specifically, 9 out of 12 FMs exhibited significant positive median Δ values, indicating that full fine-tuning outperformed linear probing across dataset-scenario pairs. Several models showed particularly strong directional consistency: BENDR and CBraMod favored full fine-tuning in 23 out of 25 scenarios, while TFM favored full fine-tuning in 24 scenarios with one tie. In contrast, EEGPT was the only model for which linear probing showed a significant advantage, whereas BrainOmni-Tiny and SingLEM did not exhibit significant differences between the two adaptation strategies. These findings reinforce our conclusion that current EEG FMs have not yet learned sufficiently universal representations for robust downstream decoding.. The results show that full fine-tuning provides a statistically significant advantage for the majority of EEG FMs. Specifically, 9 out of 12 FMs exhibited significant positive median Δ values, indicating that full fine-tuning outperformed linear probing across dataset-scenario pairs. Several models showed particularly strong directional consistency: BENDR and CBraMod favored full fine-tuning in 23 out of 25 scenarios, while TFM favored full fine-tuning in 24 scenarios with one tie. In contrast, EEGPT was the only model for which linear probing showed a significant advantage, whereas BrainOmni-Tiny and SingLEM did not exhibit significant differences between the two adaptation strategies. These findings reinforce our conclusion that current EEG FMs have not yet learned sufficiently universal representations for robust downstream decoding.

Although pre-training provides useful initialization, task-specific full-parameter adaptation remains important for most EEG FMs.

In summary, pre-trained EEG FMs demonstrated a capacity to extract transferable representations to a certain extent. However, this generalization capability remained insufficiently robust: the majority of models required fullparameter fine-tuning on downstream tasks and could not directly leverage pre-trained encoders to obtain features for effective decoding. Even the best-performing FMs in our evaluation exhibited notable performance degradation on specific tasks, indicating that achieving truly universal EEG representations remains an open challenge.

### Can FMs consistently outperform specialist models?

With the proliferation of EEG FMs, whether traditional deep learning methods remain competitive is a question worth investigating. We compared existing FMs against eight specialist models, including one traditional machine learning method, four CNN-based methods and three Transformer-based methods. These specialist models were trained from scratch using the same fine-tuning data as the FMs and evaluated on identical test sets. Figure 5 a and b presents the ranking of each model based on the number of top-1 and top-3 placements across all tasks and Natl Sci Rev, 2026, Vol. 13, nwag466 C o n fo rm e r E E G N e t T S c e p ti o n S h a ll o w C o n v T ra d it io n a l M L D e fo rm e r N e u ro -G P T C B ra M o d L M D A L a B ra M L U N A -B a s e E E G M a m b a B E N D R C N N -T B IO T T F M 0 2 4 6 8 10 Count E E G N e t C o n fo rm e r T ra d it io n a l M L N e u ro -G P T T S c e p ti o n D e fo rm e r C B ra M o d L a B ra M L U N A -B a s e L M D A 0 1 2 3 4 5 Count Ranking by top-1 counts for each model a b c d Specialist models EEG foundation models 0 4 8 12 16 Count Top-1 counts: specialist models vs. FMs Specialist models EEG foundation models 0 10 20 30 40 50 Count Top-3 counts: specialist models vs. FMs Ranking by top-3 counts for each model scenarios. Notably, EEGNet achieved the highest number of top-1 placements, demonstrating remarkable performance despite having only 2K parameters. ShallowConv obtained the highest number of top-3 placements. Among the top five models in both Fig. a and b presents the ranking of each model based on the number of top-1 and top-3 placements across all tasks and Natl Sci Rev, 2026, Vol. 13, nwag466 C o n fo rm e r E E G N e t T S c e p ti o n S h a ll o w C o n v T ra d it io n a l M L D e fo rm e r N e u ro -G P T C B ra M o d L M D A L a B ra M L U N A -B a s e E E G M a m b a B E N D R C N N -T B IO T T F M 0 2 4 6 8 10 Count E E G N e t C o n fo rm e r T ra d it io n a l M L N e u ro -G P T T S c e p ti o n D e fo rm e r C B ra M o d L a B ra M L U N A -B a s e L M D A 0 1 2 3 4 5 Count Ranking by top-1 counts for each model a b c d Specialist models EEG foundation models 0 4 8 12 16 Count Top-1 counts: specialist models vs. FMs Specialist models EEG foundation models 0 10 20 30 40 50 Count Top-3 counts: specialist models vs. FMs Ranking by top-3 counts for each model scenarios. Notably, EEGNet achieved the highest number of top-1 placements, demonstrating remarkable performance despite having only 2K parameters. ShallowConv obtained the highest number of top-3 placements. Among the top five models in both Fig. 5 a and b, four were specialist models. Specifically, EEGNet, Conformer, Traditional ML and Deformer ranked first, second, fourth and fifth in top-1 counts, respectively, while ShallowConv, EEGNet, Conformer and Deformer ranked first to fourth in top-3 counts. a and b, four were specialist models. Specifically, EEGNet, Conformer, Traditional ML and Deformer ranked first, second, fourth and fifth in top-1 counts, respectively, while ShallowConv, EEGNet, Conformer and Deformer ranked first to fourth in top-3 counts.

Furthermore, Fig. 5 c and d compares the total number of top-1 and top-3 placements achieved by specialist models versus EEG FMs. To ensure a fair comparison given the larger number of FMs, we selected the seven FMs with the highest top-3 counts for this analysis. Specialist models achieved 16 first-place finishes and 47 top-3 placements, outperforming the selected FMs. c and d compares the total number of top-1 and top-3 placements achieved by specialist models versus EEG FMs. To ensure a fair comparison given the larger number of FMs, we selected the seven FMs with the highest top-3 counts for this analysis. Specialist models achieved 16 first-place finishes and 47 top-3 placements, outperforming the selected FMs.

Overall, specialist models achieved higher average decoding accuracy than EEG FMs. A closer examination of the two evaluation scenarios reveals a more nuanced pattern. In the withinsubject few-shot scenario, specialist models obtained the majority of top-1 placements, whereas in the LOSO scenario the two groups performed comparably. This contrast suggests that current EEG FMs rely on a relatively large amount of finetuning data to realize their advantage, and that their benefit diminishes when only limited calibration data are available. We emphasize, however, that both scenarios correspond to realistic deployment settings: the LOSO scenario reflects applications with access to a labeled multi-subject corpus, while the few-shot scenario reflects rapid personalization for new users with minimal calibration.

Beyond accuracy, the two groups also differ markedly in computational cost. As measured in [Section A4](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) of the Supplementary data, the finetuning cost of EEG FMs is orders of magnitude higher than that of lightweight specialist models. For example, under the 4s, 10-channel setting, EEGPT requires 361 GFLOPs per forward pass, more than three orders of magnitude larger than the 0.35 GFLOPs of EEGNet, and its finetuning throughput is 46 times lower. This substantial overhead may limit the practicality of large EEG FMs in resource-constrained or realtime BCI applications. Taken together with the accuracy comparison, these results indicate that lightweight specialist architectures remain highly competitive in the era of FMs, particularly when computational efficiency is a critical deployment consideration. of the Supplementary data, the finetuning cost of EEG FMs is orders of magnitude higher than that of lightweight specialist models. For example, under the 4s, 10-channel setting, EEGPT requires 361 GFLOPs per forward pass, more than three orders of magnitude larger than the 0.35 GFLOPs of EEGNet, and its finetuning throughput is 46 times lower. This substantial overhead may limit the practicality of large EEG FMs in resource-constrained or realtime BCI applications. Taken together with the accuracy comparison, these results indicate that lightweight specialist architectures remain highly competitive in the era of FMs, particularly when computational efficiency is a critical deployment consideration.

To statistically verify whether EEG FMs consistently outperform specialist models, we performed a rank-based analysis using the Friedman test followed by the Nemenyi post-hoc test, with the critical difference diagram [111 ] reported in reported in [Figs S1](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data). The Friedman test revealed significant overall differences among the model rankings, confirming that the observed ranking structure was not due to random variation. Although CBraMod attained the best average rank among all compared models, the Nemenyi posthoc test showed that its difference from several top-ranked specialist models, including EEGNet, ShallowConv, Conformer, Deformer and LMDA, was not statistically significant; these specialist architectures belonged to the same non-significant group as the best-performing FM. This provides statistical support for our observation that current EEG FMs do not consistently and significantly outperform competitive specialist models trained from scratch, and that specialist architectures remain highly competitive under the present data regimes and evaluation scenarios.. The Friedman test revealed significant overall differences among the model rankings, confirming that the observed ranking structure was not due to random variation. Although CBraMod attained the best average rank among all compared models, the Nemenyi posthoc test showed that its difference from several top-ranked specialist models, including EEGNet, ShallowConv, Conformer, Deformer and LMDA, was not statistically significant; these specialist architectures belonged to the same non-significant group as the best-performing FM. This provides statistical support for our observation that current EEG FMs do not consistently and significantly outperform competitive specialist models trained from scratch, and that specialist architectures remain highly competitive under the present data regimes and evaluation scenarios.

Do EEG FMs exhibit behavior consistent with scaling laws?

Figure 6 presents the average rankings of EEG FMs across the 13 datasets under both the LOSO and few-shot scenarios. Detailed ranking results are provided in presents the average rankings of EEG FMs across the 13 datasets under both the LOSO and few-shot scenarios. Detailed ranking results are provided in [Table](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) S49. CBraMod achieved the highest overall ranking with an average rank of 6.56 and 4.0M parameters. EEGNet, a widely adopted lightweight EEG decoding backbone, attained the second position with only 2K parameters. Among the EEG FMs, the top six overall, CBraMod (4.0M), Neuro-GPT (0.16M), LaBraM (5.8M), EEGMamba (3.3M), BENDR (4.0M) and BIOT-6D (3.2M), exhibit no clear correlation between model size and downstream performance.. CBraMod achieved the highest overall ranking with an average rank of 6.56 and 4.0M parameters. EEGNet, a widely adopted lightweight EEG decoding backbone, attained the second position with only 2K parameters. Among the EEG FMs, the top six overall, CBraMod (4.0M), Neuro-GPT (0.16M), LaBraM (5.8M), EEGMamba (3.3M), BENDR (4.0M) and BIOT-6D (3.2M), exhibit no clear correlation between model size and downstream performance.

These observations indicate that, under current data regimes and training practices, increasing the parameter count of an EEG FM does not yet guarantee better downstream generalization, and the scaling behavior commonly observed in vision and language FMs has not been clearly established for EEG. This may be attributed to two factors. First, EEG data acquisition is costly in terms of time, labor and resources, resulting in limited data availability and substantial measurement noise, with a notable shortage of largescale, high-quality corpora [86 ] that may be insufficient to elicit emergent capabilities. Second, the pre-training objectives currently adopted by EEG FMs may not effectively translate increased model capacity into richer representations, so that the performance gains from enlarging the model are weaker and less consistent than the steady improvements predicted by scaling laws. Constructing large-scale, high-quality EEG corpora and developing pre-training strategies that can better exploit larger model capacity therefore remain essential directions for future research, and whether scaling laws can emerge for EEG FMs is an open question worth further investigation. that may be insufficient to elicit emergent capabilities. Second, the pre-training objectives currently adopted by EEG FMs may not effectively translate increased model capacity into richer representations, so that the performance gains from enlarging the model are weaker and less consistent than the steady improvements predicted by scaling laws. Constructing large-scale, high-quality EEG corpora and developing pre-training strategies that can better exploit larger model capacity therefore remain essential directions for future research, and whether scaling laws can emerge for EEG FMs is an open question worth further investigation.

### Comparison of different fine-tuning ratios

In the within-subject few-shot scenario, a pretrained model is expected to achieve satisfactory performance with minimal calibration data. However, many models exhibited suboptimal performance under this setting. To investigate whether this limitation is primarily attributable to insufficient fine-tuning data, we conducted an analysis across different fine-tuning data ratios, varying from 10% to 90% in increments of 20%. We selected three specialist models (EEGNet, Shallow-Conv and LMDA) and the top three EEG FMs (CBraMod, Neuro-GPT and LaBraM). The results are presented in Fig. 7 , with detailed results for all models across various datasets provided in , with detailed results for all models across various datasets provided in [Section A4](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) of the Supplementary data. Most models exhibited consistent performance improvements as the amount of fine-tuning data increased, which aligns with intuitive expectations. However, minimal calibration or even calibration-free adaptation remains a critical requirement for practical deployment. Developing models that can rapidly adapt to downstream tasks with limited data remains an open and pressing challenge. of the Supplementary data. Most models exhibited consistent performance improvements as the amount of fine-tuning data increased, which aligns with intuitive expectations. However, minimal calibration or even calibration-free adaptation remains a critical requirement for practical deployment. Developing models that can rapidly adapt to downstream tasks with limited data remains an open and pressing challenge.

### DISCUSSION

### Pre-training objectives versus downstream performance

A natural question following the taxonomy in the section 'Overview of EEG FMs' and the benchmark results in the section 'Benchmark of EEG FMs' is whether specific categories of pretraining objectives systematically yield superior downstream performance, and whether they exhibit paradigm-specific advantages. To address this question, we organize the 12 evaluated FMs by Natl Sci Rev, 2026, Vol. 13, nwag466

their pre-training objectives in [Table](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) S50[,](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) and analyze their performance across the 13 downstream datasets. Several observations can be drawn from this analysis. First, no single category of pre-training objective dominates the overall ranking. Models adopting raw-signal reconstruction (CBraMod, EEGMamba, EEGPT) span ranks from 1 to 15, while models adopting embedded-token reconstruction or prediction (Neuro-GPT, BENDR, BIOT-6D, LUNA-Base) span ranks from 7 to 18. Codebook-based objectives, including LaBraM, BrainOmni-Tiny, BrainOmni-Base and TFM, span ranks from 9 to 20. This dispersion suggests that the choice of reconstruction or prediction target alone is not a decisive factor for downstream transferability; rather, the combined effect of pretraining corpus scale, data curation, masking strategy and architectural inductive bias appears to be more influential. Second, the top-ranked FM in each major objective category, namely CBraMod (raw signals, 4.0M), Neuro-GPT (embedded tokens, 0.16M) and LaBraM (codebook index, 5.8M), achieves a competitive overall rank. This indicates that different objective families can yield useful transferable representations when paired with appropriate design choices. Third, within the codebook-based family, LaBraM, BrainOmni-Tiny, BrainOmni-Base and TFM obtain average ranks of 9.36, 12.33, 12.76 and 16.20, respectively, which do not exhibit a monotonic trend with respect to model size. This is consistent with the broader observation in the section Benchmark of EEG FMs that scaling alone does not currently guarantee improved generalization. and analyze their performance across the 13 downstream datasets. Several observations can be drawn from this analysis. First, no single category of pre-training objective dominates the overall ranking. Models adopting raw-signal reconstruction (CBraMod, EEGMamba, EEGPT) span ranks from 1 to 15, while models adopting embedded-token reconstruction or prediction (Neuro-GPT, BENDR, BIOT-6D, LUNA-Base) span ranks from 7 to 18. Codebook-based objectives, including LaBraM, BrainOmni-Tiny, BrainOmni-Base and TFM, span ranks from 9 to 20. This dispersion suggests that the choice of reconstruction or prediction target alone is not a decisive factor for downstream transferability; rather, the combined effect of pretraining corpus scale, data curation, masking strategy and architectural inductive bias appears to be more influential. Second, the top-ranked FM in each major objective category, namely CBraMod (raw signals, 4.0M), Neuro-GPT (embedded tokens, 0.16M) and LaBraM (codebook index, 5.8M), achieves a competitive overall rank. This indicates that different objective families can yield useful transferable representations when paired with appropriate design choices. Third, within the codebook-based family, LaBraM, BrainOmni-Tiny, BrainOmni-Base and TFM obtain average ranks of 9.36, 12.33, 12.76 and 16.20, respectively, which do not exhibit a monotonic trend with respect to model size. This is consistent with the broader observation in the section Benchmark of EEG FMs that scaling alone does not currently guarantee improved generalization.

A further question of practical interest is whether specific pre-training objectives are systematically advantageous for specific BCI paradigms. The per-subject results in [Tables](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) S13-S48 do not reveal a consistent pairing between objective category and paradigm. For instance, although SSVEP signals are inherently frequency-coded, FMs employing explicit frequency-domain supervision are not among the top performers on Nakanishi2015. Instead, BENDR, EEGPT and Neuro-GPT, which adopt time-domain or token-level objectives, achieve the strongest performance on this dataset. Similarly, on clinical paradigms such as TUAB and CHB-MIT, both raw-signal and embedded-token objectives can attain competitive performance, with no single family demonstrating a consistent advantage. These findings suggest that, under current data regimes and training practices, the alignment between pre-training objective and paradigm-specific signal structure is weaker than might be expected. do not reveal a consistent pairing between objective category and paradigm. For instance, although SSVEP signals are inherently frequency-coded, FMs employing explicit frequency-domain supervision are not among the top performers on Nakanishi2015. Instead, BENDR, EEGPT and Neuro-GPT, which adopt time-domain or token-level objectives, achieve the strongest performance on this dataset. Similarly, on clinical paradigms such as TUAB and CHB-MIT, both raw-signal and embedded-token objectives can attain competitive performance, with no single family demonstrating a consistent advantage. These findings suggest that, under current data regimes and training practices, the alignment between pre-training objective and paradigm-specific signal structure is weaker than might be expected.

In summary, the reconstruction objective adopted by existing EEG FMs is not a decisive factor for downstream performance. Developing more reliable pre-training strategies that can extract universal and transferable EEG representations is therefore of greater importance than the choice of reconstruction target itself, and remains an essential direction for future research.

### Paradigm-specific FMs

In real-world applications, the paradigm for a downstream task is generally determined prior to data collection. For example, stroke patients requiring exoskeleton-assisted rehabilitation are naturally suited to MI-based systems [112 ], while epilepsy monitoring demands epilepsy-specific approaches , while epilepsy monitoring demands epilepsy-specific approaches [113 ]. Therefore, when user information such as patient demographics and target applications is available, employing a paradigmspecific FM for direct adaptation represents a practical and effective strategy.. Therefore, when user information such as patient demographics and target applications is available, employing a paradigmspecific FM for direct adaptation represents a practical and effective strategy.

In recent years, several researchers have attempted to develop paradigm-specific FMs tailored to particular tasks, such as MEET [36 ] for emotion recognition, MIRepNet for emotion recognition, MIRepNet [61 ] for MI, PS-GFM for MI, PS-GFM [62 ] for sleep staging and EpilepsyFM for sleep staging and EpilepsyFM [65 ] for epilepsy detection. Among these, we compared MIRepNet, which provides open-source pretrained weights, against existing general-purpose FMs on MI tasks. for epilepsy detection. Among these, we compared MIRepNet, which provides open-source pretrained weights, against existing general-purpose FMs on MI tasks. [Section A4](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) of the Supplementary data presents detailed results on three MI datasets: BNCI2014001, BNCI2014004 and BNCI2015001. MIRepNet achieved state-of-the-art performance in terms of both subject-averaged accuracy and Cohen's Kappa. This superior performance may be attributed to the fact that paradigm-specific FMs are pre-trained exclusively on datasets from the target task and incorporate neurophysiological principles relevant to that paradigm in their pre-training strategies. Consequently, the pretrained encoder is capable of extracting taskspecific representations that facilitate rapid adaptation to downstream applications. of the Supplementary data presents detailed results on three MI datasets: BNCI2014001, BNCI2014004 and BNCI2015001. MIRepNet achieved state-of-the-art performance in terms of both subject-averaged accuracy and Cohen's Kappa. This superior performance may be attributed to the fact that paradigm-specific FMs are pre-trained exclusively on datasets from the target task and incorporate neurophysiological principles relevant to that paradigm in their pre-training strategies. Consequently, the pretrained encoder is capable of extracting taskspecific representations that facilitate rapid adaptation to downstream applications.

Given that the required paradigm is typically known before data acquisition in practical BCI deployment, developing paradigm-specific pretrained FMs represents a viable and promising research direction. Furthermore, whether auxiliary data from other paradigms can enhance pretraining for a target paradigm remains an open question worthy of further investigation.

### Effectiveness of EA

As mentioned in the section 'Data preprocessing', EA [87 ,88 ] aligns the marginal distributions across EEG trials. We compared model perfor-Natl Sci Rev, 2026, Vol. 13, nwag466 mance with and without EA on the BNCI2014001 dataset. As shown in Fig. aligns the marginal distributions across EEG trials. We compared model perfor-Natl Sci Rev, 2026, Vol. 13, nwag466 mance with and without EA on the BNCI2014001 dataset. As shown in Fig. 7 , incorporating EA during training or fine-tuning improved generalization performance for the majority of models. , incorporating EA during training or fine-tuning improved generalization performance for the majority of models.

EA normalizes the average trial covariance of each subject to the identity matrix, thereby reducing inter-subject discrepancies in second-order statistics. From a Riemannian geometry perspective, the covariance matrices of different subjects occupy distinct regions on the symmetric positivedefinite (SPD) manifold. EA re-centers each subject's covariance distribution to the identity matrix, which serves as the canonical reference point on the SPD manifold, so that the aligned trials of all subjects share a common distribution after being mapped back to the Euclidean space.

To ensure a fair evaluation, EA was applied only to the FMs whose original implementations adopt it, namely EEGPT and MIRepNet; the remaining models were evaluated without EA. This is because applying EA during fine-tuning while it was absent during pre-training, or vice versa, would introduce a mismatch between the aligned and unaligned representation spaces, thereby confounding the comparison.

Despite its effectiveness, EA has potential limitations. As a whitening transformation, EA mixes the original channels into linear combinations, which may distort the spatial structure of the electrode layout. This could be detrimental to models that explicitly rely on spatial information, such as those employing electrode coordinate encoding or graph-based representations, and may also reduce the interpretability of the learned spatial patterns. The trade-off between the cross-subject alignment provided by EA and the preservation of spatial structure therefore warrants careful consideration when applying EA to spatially aware EEG FMs.

### Future research directions

### Large-scale high-quality data construction

Non-invasive EEG signals inherently suffer from low signal-to-noise ratios due to hardware limitations, environmental interference and variations in subject attention during acquisition. Several existing approaches attempt to reconstruct raw signals during pre-training, which may inadvertently encourage models to fit noise patterns rather than learn generalizable representations beneficial for downstream tasks. Furthermore, current EEG FMs do not exhibit scaling law behavior, potentially due to the lack of largescale, high-quality EEG datasets. Liu et al. [86 ] demonstrated the importance of data quality in the MI paradigm by performing channel selec-tion based on neurophysiological principles and removing low-quality subjects. Models trained on this cleaner and smaller dataset achieved superior performance compared to those trained on uncleaned data. Therefore, constructing large-scale, high-quality EEG corpus through systematic data collection and rigorous cleaning procedures across diverse paradigms represents a critical direction for future research. demonstrated the importance of data quality in the MI paradigm by performing channel selec-tion based on neurophysiological principles and removing low-quality subjects. Models trained on this cleaner and smaller dataset achieved superior performance compared to those trained on uncleaned data. Therefore, constructing large-scale, high-quality EEG corpus through systematic data collection and rigorous cleaning procedures across diverse paradigms represents a critical direction for future research.

### Paradigm-specific FMs

As discussed above, the target paradigm is typically known prior to downstream data acquisition, making paradigm-specific FMs a practical and well-motivated approach. Recent works have explored this direction, including MEET [36 ] for emotion recognition, MIRepNet for emotion recognition, MIRepNet [61 ] for MI, PS-GFM for MI, PS-GFM [62 ] for sleep staging and EpilepsyFM for sleep staging and EpilepsyFM [65 ] for epilepsy detection. The results reported in for epilepsy detection. The results reported in [Section A4](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) of the Supplementary data for MIRep-Net demonstrate its superior performance on MI tasks. This advantage may stem from pre-training exclusively on paradigm-specific data while incorporating neurophysiological principles into the pre-training pipeline, enabling the model to learn more effective representations for the target paradigm. These findings support the validity, feasibility, and practicality of paradigm-specific FMs as a promising research direction. of the Supplementary data for MIRep-Net demonstrate its superior performance on MI tasks. This advantage may stem from pre-training exclusively on paradigm-specific data while incorporating neurophysiological principles into the pre-training pipeline, enabling the model to learn more effective representations for the target paradigm. These findings support the validity, feasibility, and practicality of paradigm-specific FMs as a promising research direction.

### Efficient pre-training strategies

Most existing approaches adopt masked reconstruction as the primary pre-training objective, targeting raw signals, frequency-domain representations or embedded tokens. However, no single model has demonstrated consistently strong performance across all tasks. Future research should address the following challenges: (i) developing more effective solutions for crossdevice heterogeneity; (ii) designing pre-training strategies that enable models to learn truly universal and transferable representations; and (iii) exploring efficient fine-tuning strategies that facilitate rapid adaptation to new tasks, including methods to achieve competitive performance with less calibration data and techniques to accelerate distribution alignment between pre-trained models and downstream data. As a preliminary step in the latter direction, we conducted a parameter-efficient fine-tuning experiment, reported in [Section A4](https://academic.oup.com/nsr/article-lookup/doi/10.1093/nsr/nwag466#supplementary-data) of the Supplementary data. of the Supplementary data.

### CONCLUSION

This paper has presented EEG-FM-Compass, a comprehensive benchmark for EEG FMs in BCIs. We reviewed 55 studies and distilled their Natl Sci Rev, 2026, Vol. 13, nwag466 common pipeline components and pre-training objectives into a unified framework that enables structured comparison across heterogeneous devices and paradigms. Based on this analysis, we established a benchmark that evaluates 12 opensource EEG FMs alongside competitive specialist baselines across 13 datasets spanning 9 representative BCI paradigms, under both cross-subject LOSO and within-subject few-shot evaluation protocols.

The experimental results indicate that current EEG FMs have not yet achieved universally transferable representations. Specifically, fullparameter fine-tuning consistently provides substantial advantages over linear probing, suggesting that pre-trained encoders cannot be directly employed as fixed feature extractors across diverse downstream tasks. Furthermore, specialist models trained from scratch remain highly competitive, and increasing model size alone does not guarantee improved generalization. These findings highlight the need for future research on advancing pre-training strategies, as well as enhancing robustness to noise and cross-task heterogeneity.

> 1 Figure 1 . Figure 1. Overview of EEG FMs. Models are pre-trained on large-scale heterogeneous EEG data collected from devices with diverse electrode configurations across various BCI paradigms. Through self-supervised pre-training, the learned representations may generalize to a wide range of downstream tasks.

> 2 Figure 2 . Figure 2. Overview of the EEG FM pre-training pipeline and benchmarking scenarios. (a) Raw EEG trials are first standardized through channel selection or unification, followed by dataset-dependent preprocessing and normalization/alignment. The standardized signals are then used for self-supervised pre-training with representative objectives: (i) masked reconstruction of raw EEG signals in the time domain; (ii) masked reconstruction of embedded tokens after tokenization; (iii) frequency-domain reconstruction, where the target can be the spectrogram, spectral amplitude or phase-related representation; (iv) codebook-based reconstruction, where a tokenizer maps the signal to discrete codebook indices or embeddings and the model learns to predict the corresponding discrete units; and (v) autoregressive or causal reconstruction using causal masking, implemented with causal Transformer blocks or LLMs. (b) The 13 downstream datasets spanning 9 representative BCI paradigms, including MI, P300, SSVEP, clinical detection, emotion recognition, visual decoding, fatigue detection, sleep stage analysis and workload detection. (c) Illustration of the two evaluation scenarios: the LOSO scenario, which aggregates labeled data from multiple subjects for fine-tuning and evaluates on a held-out subject, and the within-subject few-shot scenario, which uses only a small amount of labeled data from the target subject for adaptation.

> 3 Figure 3 . Figure 3. Statistical overview of 55 existing EEG FMs. (a-h) Distribution of key model characteristics: year of publication, model scope (generalized vs. paradigm-specific), signal modality, backbone architecture, model size, EEG resampling rate, masking strategy and pre-training objective. (i-k) Dataset usage statistics: (i) frequency of datasets used during pre-training, (j) frequency of datasets used for downstream evaluation, and (k) combined frequency across both pre-training and downstream stages.

> spec mse is used by BrainBERT and Mentality; L sa mse is used by EEGFormer; L bp mse is used by Uni-NTFM; and L freq mse is used by HEAR and SAMBA as a frequency-domain reconstruction term. Brain-OF uses a robust smooth-ℓ 1 variant for spectralamplitude reconstruction, denoted by L sa s-l1 . Some models use discrete spectral pseudolabels instead of continuous spectral regression.

> 4 Figure 4 .C Figure 4. t -distributed stochastic neighbor embedding ( t -SNE) visualization of the SEED and TUAB datasets.

> 5 Figure 5 . Figure 5. Comparison of ranking performance between specialist models and FMs. Panels (a) and (b) show the number of top-1 and top-3 placements for individual models across all tasks and scenarios. Panels (c) and (d) compare the aggregate top-1 and top-3 counts between specialist models and the seven bestperforming FMs.

> 6 Figure 6 . Figure 6. Overall ranking of EEG FMs with respect to release date and model size (bubble size indicates parameter count; lower rank is better).

> 7 Figure 7 . Figure 7. Performance comparison across different fine-tuning data ratios and the impact of EA. (a and b) Accuracy comparison on the BNCI2014001 dataset (MI paradigm) and the Nakanishi2015 dataset (SSVEP paradigm) with finetuning ratios varying from 10% to 90%. (c) Impact of EA on model performance on the BNCI2014001 dataset.

> 1 Table 1 . Comparative overview of EEG FMs. '-' indicates that the corresponding information was not reported in the original paper. Bold represents open source.

> 1 Table 1 . Continued

> 2 Table 2 . Benchmark performance. The best metrics are marked in bold, and the second best by an underline. ‡ indicates that the corresponding dataset was used during pre-training of the model.

> 2 Table 2 . Continued

> 3 Table 3 . Benchmark performance. The best metrics are marked in bold, and the second best by an underline. ‡ indicates that the corresponding dataset was used during pre-training of the model.

> 3 Table 3 . Continued

## References

- Nicolas-Alonso Lf And Gomez-Gil, J. [Brain computer interfaces, a review](https://doi.org/10.3390/s120201211). Sensors. 2012
- Z Wang, S Li, D Wu. [Canine EEG helps human: crossspecies and cross-modality epileptic seizure detection via multi-space alignment](https://doi.org/10.1093/nsr/nwaf086). Natl Sci Rev. 2025
- Y Li, J Pan, J Long. [Multimodal BCIs: target detection, multidimensional control, and awareness evaluation in patients with disorder of consciousness](https://doi.org/10.1109/JPROC.2015.2469106). Proc IEEE. 2016
- D Wu, B L Lu, B Hu. [Affective brain-computer interfaces (aBCIs): a tutorial](https://doi.org/10.1109/JPROC.2023.3277471). Proc IEEE. 2023
- U K Patel, A Anwar, S Saleem. [Artificial intelligence as an emerging technology in the current care of neurological disorders](https://doi.org/10.1007/s00415-019-09518-3). J Neurol. 2021
- M K Kumar, B D Parameshachari, S Prabu. Comparative analysis to identify efficient technique for interfacing BCI system. IOP Conference Series: Materials Science and Engineering. 2020
- F Dehais, A Lafont, R Roy. [A neuroergonomics approach to mental workload, engagement and human performance](https://doi.org/10.3389/fnins.2020.00268). Front Neurosci. 2020
- T Proix, Delgado Saa, J, Christen A. [Imagined speech can be decoded from low-and cross-frequency intracranial EEG features](https://doi.org/10.1038/s41467-021-27725-3). Nat Commun. 2022
- Z Jia, H Wang, Y Shen. [Magnetoencephalography (MEG) based non-invasive Chinese speech decoding](https://doi.org/10.1088/1741-2552/ae1ea2). J Neural Eng. 2025
- R T Schirrmeister, J T Springenberg, Ldj Fiederer. [Deep learning with convolutional neural networks for EEG decoding and visualization](https://doi.org/10.1002/hbm.23730). Hum Brain Mapp. 2017
- V J Lawhern, A J Solon, N R Waytowich. [EEGNet: a compact convolutional neural network for EEG-based braincomputer interfaces](https://doi.org/10.1088/1741-2552/aace8c). J Neural Eng. 2018
- H Wu, Y Niu, F Li. [A parallel multiscale filter bank convolutional neural networks for motor imagery EEG classification](https://doi.org/10.3389/fnins.2019.01275). Front Neurosci. 2019
- R Mane, N Robinson, A P Vinod. A multi-view CNN with novel variance layer for motor imagery brain computer interface. 42nd Annual International Conference of the IEEE Engineering in Medicine and Biology Society. 2020
- Y Song, Q Zheng, B Liu. [EEG conformer: convolutional transformer for EEG decoding and visualization](https://doi.org/10.1109/TNSRE.2022.3230250). IEEE Trans Neural Syst Rehabil Eng. 2022
- F Q Zhang, Z J Mao, Y F Huang. Deep learning models for EEG-based rapid serial visual presentation event classification. J Inf Hiding Multimed Signal Process. 2018
- E Santamaria-Vazquez, V Martinez-Cagigal, F Vaquerizo-Villar. [EEG-inception: a novel deep convolutional neural network for assistive ERP-based brain-computer interfaces](https://doi.org/10.1109/TNSRE.2020.3048106). IEEE Trans Neural Syst Rehabil Eng. 2020
- J Jin, R Xu, I Daly. [MOCNN: a multiscale deep convolutional neural network for ERP-based brain-computer interfaces](https://doi.org/10.1109/TCYB.2024.3390805). IEEE Trans Cybern. 2024
- Natl Sci Rev. 2026
- T Song, W Zheng, P Song. [EEG emotion recognition using dynamical graph convolutional neural networks](https://doi.org/10.1109/TAFFC.2018.2817622). IEEE Trans Affect Comput. 2018
- P Zhong, D Wang, C Miao. [EEG-based emotion recognition using regularized graph neural networks](https://doi.org/10.1109/TAFFC.2020.2994159). IEEE Trans Affect Comput. 2020
- Y Ding, N Robinson, C Tong. [LGGNet: learning from local-globalgraph representations for brain-computer interface](https://doi.org/10.1109/TNNLS.2023.3236635). IEEE Trans Neural Netw Learn Syst. 2023
- A Supratak, H Dong, C Wu. [DeepSleepNet: a model for automatic sleep stage scoring based on raw single-channel EEG](https://doi.org/10.1109/TNSRE.2017.2721116). IEEE Trans Neural Syst Rehabil Eng. 2017
- J Jing, W Ge, S Hong. [Development of expert-level classification of seizures and rhythmic and periodic patterns during EEG interpretation](https://doi.org/10.1212/WNL.0000000000207127). Neurology. 2023
- D Liu, S Li, Z Wang. [SDDA: spatial distillation based distribution alignment for cross-headset EEG classification](https://doi.org/10.1109/TBME.2025.3631604). IEEE Trans Biomed Eng. 2026
- X Chen, S Li, D Wu. [AFPM: alignment-based frame patch modeling for cross-dataset EEG decoding](https://doi.org/10.1007/s11432-025-4736-2). Sci China Inf Sci. 2026
- H Naveed, A U Khan, S Qiu. [A comprehensive overview of large language models](https://doi.org/10.1145/3744746). ACM Trans Intell Syst Technol. 2025
- X Liu, T Zhou, C Wang. [Toward the unification of generative and discriminative visual foundation model: a survey](https://doi.org/10.1007/s00371-024-03608-8). Vis Comput. 2025
- Y Yao, H Wang, L Chen. [Foundation models for EEG decoding: current progress and prospective research](https://doi.org/10.1088/1741-2552/ae17e9). J Neural Eng. 2025
- D Kostas, S Aroca-Ouellette, F Rudzicz. [BENDR: using transformers and a contrastive self-supervised learning task to learn from massive amounts of EEG data](https://doi.org/10.3389/fnhum.2021.653659). Front Hum Neurosci. 2021
- C Wang, V Subramaniam, A U Yaari. BrainBERT: self-supervised representation learning for intracranial recordings. International Conference on Learning Representations , poster. 2023
- D Cai, J Chen, Y Yang. MBrain: a multi-channel self-supervised learning framework for brain signals. Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 2023
- C Yang, M B Westover, J Sun. BIOT: biosignal transformer for cross-data learning in the wild. Advances in Neural Information Processing Systems. 2023
- D Zhang, Z Yuan, Y Yang. Foundation model for intracranial neural signal. Advances in Neural Information Processing Systems. 2023
- W Jiang, L Zhao, B L Lu. Large brain model for learning generic representations with tremendous EEG data in BCI. International Conference on Learning Representations. 2024
- Mentality: a Mamba-based approach towards foundation models for EEG
- W Cui, W Jeong, P Thölke. Neuro-GPT: towards a foundation model for EEG. IEEE International Symposium on Biomedical Imaging
- E Shi, S Yu, Y Kang. [MEET: a multi-band EEG transformer for brain states decoding](https://doi.org/10.1109/TBME.2023.3339892). IEEE Trans Biomed Eng. 2023
- Y Chen, K Ren, K Song. EEGFormer: towards transferable and interpretable large-scale EEG foundation model. AAAI Spring Symposium on Clinical Foundation Models. 2024
- BrainWave: a brain signal foundation model for clinical
- W Jiang, Y Wang, B L Lu. NeuroLM: a universal multi-task foundation model for bridging the gap between language and EEG signals. International Conference on Learning Representations. 2025
- D Zhang, Z Yuan, J Chen. Brant-X: a unified physiological signal alignment framework. Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. 2024
- FoME: a foundation model for EEG using adaptive temporal-lateral attention scaling
- G Wang, W Liu, Y He. EEGPT: pretrained transformer for universal and reliable representation of EEG signals. Advances in Neural Information Processing Systems. 2024
- EEGPT: unleashing the potential of EEG generalist foundation model by autoregressive pre-training
- L Wang, T Suzumura, H Kanezashi. GEFM: graph-enhanced EEG foundation model. 47th Annual International Conference of the IEEE
- J Wang, S Zhao, Z Luo. CBraMod: a criss-cross brain foundation model for EEG decoding. International Conference on Learning Representations. 2025
- CEReBrO: Compact encoder for representations of brain oscillations using efficient alternating attention
- LEAD: large foundation model for EEG-based Alzheimer's disease detection
- FEMBA: efficient and scalable EEG analysis with a bidirectional mamba foundation model
- Large cognition model: towards pretrained EEG foundation model
- J Pradeepkumar, X Piao, Z Chen. Tokenizing single-channel EEG with time-frequency motif learning. International Conference on Learning Representations. 2026
- Z Li, W L Zheng, B L Lu. Gram: a large-scale general EEG model for raw data classification and restoration tasks. IEEE International Conference on Acoustics, Speech and Signal Processing
- ALFEE: adaptive large foundation model for EEG representation
- Q Xiao, Z Cui, C Zhang. BrainOmni: a brain foundation model for unified EEG and MEG signals. Advances in Neural Information Processing Systems. 2025
- EEG foundation models for BCI learn diverse features of electrophysiology
- J Ma, F Wu, Q Lin. CodeBrain: bridging decoupled tokenizer and multi-scale architecture for EEG foundation model. International Conference on Learning Representations
- DIVER-0: a fully channel equivariant EEG foundation model
- UniMind: unleashing the power of LLMs for unified multi-task brain decoding
- Y Zhou, J Wu, Z Ren. CSBrain: a cross-scale spatiotemporal brain foundation model for EEG decoding. Advances in Neural Information Processing Systems. 2025
- Natl Sci Rev. 2026
- Y Zhang, Y Yu, H Li. [DMAE-EEG: a pretraining framework for EEG spatiotemporal representation learning](https://doi.org/10.1109/TNNLS.2025.3581991). IEEE Trans Neural Netw Learn Syst. 2025
- J Wang, S Zhao, Z Luo. [EEGMamba: an EEG foundation model with mamba](https://doi.org/10.1016/j.neunet.2025.107816). Neural Netw. 2025
- D Liu, Z Chen, J Luo. [MIRepNet: a pipeline and pre-trained model for EEG-based motor imagery classification](https://doi.org/10.1016/j.knosys.2026.115966). Knowl Based Syst. 2026
- Foundation models reveal untapped health information in human polysomnographic sleep data
- EEGDM: EEG representation learning via generative diffusion model
- CoMET: a contrastive-masked brain foundation model for universal EEG representation
- Z Li, N Zhu, Y Chen. [EpilepsyFM: a domain-specific foundation model for epileptic representation learning using EEG signals](https://doi.org/10.1016/j.neunet.2025.108060). Neural Netw. 2026
- SingLEM: single-channel large EEG model
- BrainPro: towards large-scale brain stateaware EEG representation learning
- Z Chen, Y Zhang, Q Lan. Uni-NTFM: a unified foundation model for EEG signal representation learning. International Conference on Learning Representations. 2026
- ELASTIQ: EEG-language alignment with semantic task instruction and querying
- K Avramidis T Feng W Jeong arXiv:2510.09095 Neural codecs as biosignal tokenizers [preprint
- HEAR: an EEG foundation model with heterogeneous electrode adaptive representation
- NeuroRVQ: multi-scale EEG tokenization for generative large brainwave models
- Z Fang, C Li, H Zhou. [NeurIPT: foundation model for neural interfaces](https://doi.org/10.52202/085713-5043). Advances in Neural Information Processing Systems. 2025
- Y El Ouahidi, J Lys, P Thölke. [REVE: a foundation model for EEG -adapting to any setup with large-scale pretraining on 25,000 subjects](https://doi.org/10.52202/085713-0760). Advances in Neural Information Processing Systems. 2025
- Q Zhang, J Zhong, Z Li. [Multi-dataset joint pre-training of emotional EEG enables generalizable affective computing](https://doi.org/10.52202/085713-5515). Advances in Neural Information Processing Systems. 2025
- B Döner, T M Ingolfsson, L Benini. LUNA: efficient and topologyagnostic foundation model for EEG signal analysis. Advances in Neural Information Processing Systems. 2025
- W Yang, W Yan, W Liu. [THD-BAR: topology hierarchical derived brain autoregressive modeling for EEG generic representations](https://doi.org/10.52202/085713-5025). Advances in Neural Information Processing Systems. 2025
- EEG-X: device-agnostic and noiserobust foundation model for EEG
- SAMBA: toward a long-context EEG foundation model via spatial embedding and differential Mamba
- DeeperBrain: a neuro-grounded EEG foundation model towards universal BCI
- X Gao, D Wang, Y Zhao. [EEGMoE: a domain-decoupled mixture-ofexperts model for self-supervised EEG representation learning](https://doi.org/10.1109/TNNLS.2026.3652277). IEEE Trans Neural Netw Learn Syst. 2026
- Brain-OF: an omnifunctional foundation model for fMRI
- B Burle, L Spieser, C Roger. [Spatial and temporal resolutions of EEG: Is it really black and white? A scalp current density view](https://doi.org/10.1016/j.ijpsycho.2015.05.004). Int J Psychophysiol. 2015
- J Schneider, C Meske, P Kuss. [Foundation models: a new paradigm for artificial intelligence](https://doi.org/10.1007/s12599-024-00851-0). Bus Inf Syst Eng. 2024
- M Awais, M Naseer, S Khan. [Foundation models defining a new era in vision: a survey and outlook](https://doi.org/10.1109/TPAMI.2024.3506283). IEEE Trans Pattern Anal Mach Intell. 2025
- CLEAN-MI: a scalable and efficient pipeline for constructing high-quality neurodata in motor imagery paradigm
- H He, D Wu. [Transfer learning for brain-computer interfaces: a Euclidean space data alignment approach](https://doi.org/10.1109/TBME.2019.2913914). IEEE Trans Biomed Eng. 2020
- D Wu. [Revisiting Euclidean alignment for transfer learning in EEG-based brain-computer interfaces](https://doi.org/10.1088/1741-2552/addd49). J Neural Eng. 2025
- M Tangermann, K R Müller, A Aertsen. [Review of the BCI competition IV](https://doi.org/10.3389/fnins.2012.00055). Front Neurosci. 2012
- R Leeb, F Lee, C Keinrath. [Brain-computer communication: motivation, aim, and impact of exploring a virtual apartment](https://doi.org/10.1109/TNSRE.2007.906956). IEEE Trans Neural Syst Rehabil Eng. 2007
- J Faller, C Vidaurre, T Solis-Escalante. [Autocalibration and recurrent adaptation: towards a plug and play online ERD-BCI](https://doi.org/10.1109/TNSRE.2012.2189584). IEEE Trans Neural Syst Rehabil Eng. 2012
- A Riccio, L Simione, F Schettini. [Attention and P300-based BCI performance in people with amyotrophic lateral sclerosis](https://doi.org/10.3389/fnhum.2013.00732). Front Hum Neurosci. 2013
- Application of machine learning to epileptic seizure onset detection and treatment. 2009
- S Lopez, G Suarez, D Jungreis. Automated identification of abnormal adult EEGs. IEEE Signal Processing in Medicine and Biology Symposium. 2015
- B Kemp, A H Zwinderman, B Tuk. [Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG](https://doi.org/10.1109/10.867928). IEEE Trans Biomed Eng. 2000
- W L Zheng, B L Lu. [Investigating critical frequency bands and channels for EEG-based emotion recognition with deep neural networks](https://doi.org/10.1109/TAMD.2015.2431497). IEEE Trans Auton Ment Dev. 2015
- M Nakanishi, Y Wang, Y T Wang. [A comparison study of canonical correlation analysis based methods for detecting steady-state visual evoked potentials](https://doi.org/10.1371/journal.pone.0140703). PLoS One. 2015
- I Zyma, S Tukaev, I Seleznov. [Electroencephalograms during mental arithmetic task performance](https://doi.org/10.3390/data4010014). Data. 2019
- A T Gifford, K Dwivedi, G Roig. [A large and rich EEG dataset for modeling human visual object recognition](https://doi.org/10.1016/j.neuroimage.2022.119754). Neuroimage. 2022
- W L Zheng, B L Lu. [A multimodal approach to estimating vigilance using EEG and forehead EOG](https://doi.org/10.1088/1741-2552/aa5a98). J Neural Eng. 2017
- B Blankertz, R Tomioka, S Lemm. [Optimizing spatial filters for robust EEG single-trial analysis](https://doi.org/10.1109/MSP.2008.4408441). IEEE Signal Process Mag. 2007
- Natl Sci Rev. 2026
- B Rivet, A Souloumiac, V Attina. [xDAWN algorithm to enhance evoked potentials: application to brain-computer interface](https://doi.org/10.1109/TBME.2009.2012869). IEEE Trans Biomed Eng. 2009
- M Zuo, B Yu, L Sui. [Classification of EEG evoked in 2D and 3D virtual reality: traditional machine learning versus deep learning](https://doi.org/10.1088/2057-1976/ad89c5). Biomed Phys Eng Express. 2024
- U Lal, Mathavu Vasanthsena, S Hoblidar, A. [Temporal feature extraction and machine learning for classification of sleep stages using telemetry polysomnography](https://doi.org/10.3390/brainsci13081201). Brain Sci. 2023
- M Nakanishi, Y Wang, X Chen. [Enhancing detection of SSVEPs for a high-speed brain speller using task-related component analysis](https://doi.org/10.1109/TBME.2017.2694818). IEEE Trans Biomed Eng. 2017
- W Wu, W Sun, Q J Wu. [Multimodal vigilance estimation using deep learning](https://doi.org/10.1109/TCYB.2020.3022647). IEEE Trans Cybern. 2020
- Z Miao, M Zhao, X Zhang. [LMDA-Net: a lightweight multidimensional attention network for general EEG-based brain-computer interfaces and interpretability](https://doi.org/10.1016/j.neuroimage.2023.120209). Neuroimage. 2023
- Y Ding, N Robinson, S Zhang. [TSception: capturing temporal dynamics and spatial asymmetry from EEG for emotion recognition](https://doi.org/10.1109/TAFFC.2022.3169001). IEEE Trans Affect Comput. 2022
- W Y Peh, Y Yao, J Dauwels. Transformer convolutional neural networks for automated artifact detection in scalp EEG. 44th Annual International Conference of the IEEE Engineering in Medicine and Biology Society. 2022
- Y Ding, Y Li, H Sun. [EEG-Deformer: a dense convolutional transformer for brain-computer interfaces](https://doi.org/10.1109/JBHI.2024.3504604). IEEE J Biomed Health Inform. 2025
- J Demšar. [Statistical comparisons of classifiers over multiple data sets](https://doi.org/10.5555/1248547.1248548). J Mach Learn Res. 2006
- J Li, X Gu, S Qiu. [A survey of wearable lower extremity neurorehabilitation exoskeleton: sensing, gait dynamics, and human-robot collaboration](https://doi.org/10.1109/TSMC.2024.3369071). IEEE Trans Syst Man Cybern Syst. 2024
- B Hermann, D W Loring, S Wilson. [Paradigm shifts in the neuropsychology of epilepsy](https://doi.org/10.1017/S1355617717000650). J Int Neuropsychol Soc. 2017
