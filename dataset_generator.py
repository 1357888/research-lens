"""
dataset_generator.py
────────────────────
Generates a synthetic but realistic research-paper dataset of 1200 papers
across 10 domains with controlled outliers (10-20 %).

Domains (normal):
  0 – Machine Learning
  1 – Natural Language Processing
  2 – Computer Vision
  3 – Bioinformatics
  4 – Quantum Computing
  5 – Robotics & Autonomous Systems
  6 – Climate & Environmental Science
  7 – Neuroscience & Brain-Computer Interfaces
  8 – Cybersecurity & Cryptography
  9 – Materials Science & Nanotechnology

Outlier types:
  • cross-domain (combines two distant domains)
  • noisy (garbled / nonsensical text)
  • rare (extremely niche / esoteric)
"""

import random
import uuid
import pandas as pd
from pathlib import Path

random.seed(42)

# ──────────────────────────────────────────────────────────────────────────────
# Domain templates
# ──────────────────────────────────────────────────────────────────────────────

DOMAINS = {
    "Machine Learning": {
        "keywords": [
            "gradient descent", "neural network", "deep learning", "backpropagation",
            "convolutional", "recurrent", "transformer", "attention mechanism",
            "regularization", "dropout", "batch normalization", "hyperparameter",
            "overfitting", "generalization", "loss function", "optimizer",
            "stochastic", "feature extraction", "representation learning",
            "transfer learning", "meta-learning", "few-shot learning",
            "self-supervised", "contrastive learning", "knowledge distillation",
        ],
        "title_templates": [
            "Efficient {kw1} via {kw2} Optimization",
            "A {kw1} Approach to {kw2} in Large-Scale Settings",
            "Improving {kw1} with {kw2}: A Comprehensive Study",
            "Towards Robust {kw1}: Leveraging {kw2}",
            "{kw1}-Augmented {kw2} for Enhanced Generalization",
        ],
        "abstract_templates": [
            (
                "We propose a novel approach to {kw1} that leverages {kw2} to achieve "
                "state-of-the-art performance on benchmark datasets. Our method addresses "
                "the challenge of {kw3} by incorporating {kw4} into the training pipeline. "
                "Experimental results demonstrate significant improvements in {kw5} "
                "compared to existing baselines. We further analyze the role of {kw6} "
                "in the context of modern {kw1} frameworks."
            ),
            (
                "This paper presents a comprehensive study of {kw1} techniques applied "
                "to large-scale learning problems. We introduce a {kw2} mechanism that "
                "mitigates the effects of {kw3} and improves {kw4}. Our empirical "
                "analysis covers multiple datasets and shows that {kw5} consistently "
                "outperforms {kw6}-based methods under various conditions."
            ),
        ],
    },
    "Natural Language Processing": {
        "keywords": [
            "language model", "tokenization", "BERT", "GPT", "sentiment analysis",
            "named entity recognition", "question answering", "text classification",
            "semantic similarity", "word embeddings", "sequence-to-sequence",
            "machine translation", "coreference resolution", "dependency parsing",
            "summarization", "dialogue systems", "pre-training", "fine-tuning",
            "zero-shot", "prompt engineering", "retrieval-augmented generation",
            "information extraction", "text generation", "multilingual",
        ],
        "title_templates": [
            "Cross-Lingual {kw1} with {kw2}",
            "Efficient {kw1} via {kw2} Pre-Training",
            "A Unified Framework for {kw1} and {kw2}",
            "{kw2}-Enhanced {kw1} for Low-Resource Settings",
            "Scaling {kw1} with {kw2}: Lessons from Large Corpora",
        ],
        "abstract_templates": [
            (
                "We investigate the problem of {kw1} in multilingual settings using {kw2}. "
                "Our approach builds on {kw3} and extends it with {kw4} to handle "
                "low-resource languages effectively. We evaluate on standard benchmarks "
                "for {kw5} and achieve competitive results. The role of {kw6} in "
                "cross-lingual transfer is analyzed in depth."
            ),
            (
                "This work proposes a {kw1} model pre-trained on {kw2} corpora. "
                "We introduce a novel {kw3} objective that captures {kw4} structure. "
                "Fine-tuning experiments on {kw5} tasks demonstrate that our model "
                "generalizes well across domains. We also study the impact of {kw6} "
                "on downstream task performance."
            ),
        ],
    },
    "Computer Vision": {
        "keywords": [
            "image segmentation", "object detection", "convolutional neural network",
            "feature pyramid", "anchor-based", "anchor-free", "YOLO", "ResNet",
            "Vision Transformer", "self-attention", "data augmentation",
            "semi-supervised", "panoptic segmentation", "depth estimation",
            "optical flow", "generative adversarial network", "style transfer",
            "3D reconstruction", "point cloud", "stereo vision", "face recognition",
            "video understanding", "action recognition", "pose estimation",
        ],
        "title_templates": [
            "Real-Time {kw1} Using {kw2} Architecture",
            "Towards Accurate {kw1}: A {kw2}-Based Approach",
            "{kw1} with {kw2}: Scaling to High-Resolution Images",
            "Unified {kw1} and {kw2} via {kw3}",
            "Robust {kw1} Under Adverse Conditions Using {kw2}",
        ],
        "abstract_templates": [
            (
                "We present a novel {kw1} framework built on {kw2}. The proposed "
                "architecture incorporates {kw3} to handle {kw4} at multiple scales. "
                "We evaluate our method on standard {kw1} benchmarks and outperform "
                "previous state-of-the-art by a significant margin. Ablation studies "
                "confirm the contribution of {kw5} and {kw6}."
            ),
            (
                "This paper addresses the challenge of {kw1} in real-world scenarios. "
                "We introduce a {kw2}-based model that uses {kw3} for feature extraction. "
                "Our system achieves {kw4}-level accuracy while remaining efficient. "
                "We further demonstrate that {kw5} significantly improves robustness "
                "against {kw6} perturbations."
            ),
        ],
    },
    "Bioinformatics": {
        "keywords": [
            "genomics", "proteomics", "DNA sequencing", "gene expression",
            "single-cell RNA", "CRISPR", "variant calling", "phylogenetics",
            "protein folding", "AlphaFold", "molecular dynamics", "drug discovery",
            "biomarker", "metabolomics", "transcriptomics", "epigenomics",
            "metagenomics", "pathway analysis", "network biology", "structural biology",
            "multiple sequence alignment", "hidden Markov model", "genome assembly",
            "RNA-seq", "ChIP-seq",
        ],
        "title_templates": [
            "Deep Learning for {kw1} in {kw2} Datasets",
            "A Computational Framework for {kw1} Using {kw2}",
            "Accurate {kw1} Prediction via {kw2} Models",
            "Integrating {kw1} and {kw2} for Personalized Medicine",
            "{kw1}-Guided {kw2} Analysis at Scale",
        ],
        "abstract_templates": [
            (
                "We develop a computational pipeline for {kw1} that integrates {kw2} data. "
                "Our approach employs {kw3} to identify {kw4} patterns across samples. "
                "Validation on {kw5} datasets demonstrates high accuracy in {kw6} prediction. "
                "The pipeline is released as open-source software."
            ),
            (
                "This study applies {kw1} methods to large-scale {kw2} data. We show "
                "that {kw3} can effectively capture {kw4} signals. Our results on {kw5} "
                "benchmarks outperform traditional {kw6}-based approaches and suggest "
                "new directions for personalized medicine."
            ),
        ],
    },
    "Quantum Computing": {
        "keywords": [
            "qubit", "quantum entanglement", "quantum circuit", "quantum gate",
            "superposition", "quantum error correction", "variational quantum eigensolver",
            "quantum annealing", "Grover's algorithm", "Shor's algorithm",
            "quantum advantage", "noisy intermediate-scale quantum", "NISQ",
            "quantum machine learning", "quantum supremacy", "decoherence",
            "quantum cryptography", "BB84 protocol", "topological qubit",
            "quantum simulation", "Hamiltonian", "quantum speedup",
            "quantum neural network", "parameterized quantum circuit",
        ],
        "title_templates": [
            "Variational {kw1} for {kw2} on NISQ Devices",
            "Error Mitigation Strategies for {kw1} Circuits",
            "Quantum {kw1}: A Path Towards {kw2}",
            "Benchmarking {kw1} Algorithms on Real Quantum Hardware",
            "{kw1}-Enhanced {kw2} via Parameterized Circuits",
        ],
        "abstract_templates": [
            (
                "We investigate {kw1} algorithms for solving {kw2} problems on "
                "near-term quantum hardware. Our approach employs {kw3} to reduce "
                "the impact of {kw4}. Experiments on {kw5} devices show a {kw6} "
                "speedup compared to classical baselines under realistic noise models."
            ),
            (
                "This paper introduces a {kw1}-based framework for {kw2} on NISQ devices. "
                "We propose {kw3} as a means to mitigate {kw4} errors. Simulation and "
                "hardware experiments confirm that {kw5} provides an advantage for "
                "specific {kw6} problem instances."
            ),
        ],
    },
    "Robotics & Autonomous Systems": {
        "keywords": [
            "reinforcement learning", "motion planning", "SLAM", "sensor fusion",
            "autonomous navigation", "robot manipulation", "imitation learning",
            "sim-to-real transfer", "LiDAR", "point cloud", "inverse kinematics",
            "model predictive control", "multi-agent systems", "swarm robotics",
            "human-robot interaction", "semantic mapping", "path planning",
            "obstacle avoidance", "dexterous manipulation", "mobile robot",
            "trajectory optimization", "collision avoidance", "task and motion planning",
            "policy gradient", "actor-critic",
        ],
        "title_templates": [
            "Learning {kw1} Policies for {kw2} Tasks",
            "Robust {kw1} via {kw2} in Unstructured Environments",
            "Sim-to-Real Transfer for {kw1} Using {kw2}",
            "Efficient {kw1} with {kw2}: A Real-World Study",
            "Towards Safe {kw1}: Integrating {kw2} and {kw3}",
        ],
        "abstract_templates": [
            (
                "We present a {kw1} framework for autonomous {kw2} in complex environments. "
                "Our approach combines {kw3} with {kw4} to achieve robust performance. "
                "We evaluate in both simulation and real-world settings, demonstrating "
                "significant improvements in {kw5} and {kw6} compared to prior methods."
            ),
            (
                "This paper addresses the challenge of {kw1} for robotic systems. "
                "We introduce a {kw2}-based policy that leverages {kw3} to handle "
                "real-world {kw4} scenarios. Experiments on {kw5} benchmarks show "
                "that our method generalizes well and achieves strong {kw6} performance."
            ),
        ],
    },
    "Climate & Environmental Science": {
        "keywords": [
            "climate change", "carbon emissions", "greenhouse gases", "global warming",
            "renewable energy", "solar irradiance", "wind energy", "sea level rise",
            "arctic ice", "biodiversity", "ecosystem", "carbon capture",
            "climate model", "general circulation model", "IPCC", "radiative forcing",
            "extreme weather", "drought", "flood prediction", "ocean acidification",
            "deforestation", "sustainable development", "remote sensing",
            "satellite imagery", "atmospheric CO2",
        ],
        "title_templates": [
            "Predicting {kw1} Patterns Using {kw2} Models",
            "Assessing the Impact of {kw1} on {kw2} Ecosystems",
            "Machine Learning for {kw1} Forecasting: A {kw2} Perspective",
            "{kw1} Monitoring via {kw2} Remote Sensing",
            "Towards {kw1} Mitigation: Leveraging {kw2} Technologies",
        ],
        "abstract_templates": [
            (
                "We apply deep learning to the problem of {kw1} using {kw2} observations. "
                "Our model captures {kw3} dynamics and outperforms traditional {kw4} "
                "approaches. We validate against {kw5} reanalysis data and show strong "
                "predictive skill for {kw6} scenarios over the next decade."
            ),
            (
                "This study investigates the relationship between {kw1} and {kw2} at "
                "regional scales. Using {kw3} data and {kw4} analysis, we identify "
                "key drivers of {kw5} variability. Our findings have implications for "
                "{kw6} policy and sustainable resource management."
            ),
        ],
    },
    "Neuroscience & Brain-Computer Interfaces": {
        "keywords": [
            "electroencephalography", "EEG", "fMRI", "neural decoding", "BCI",
            "motor imagery", "spike sorting", "neural signal processing",
            "brain connectivity", "resting-state networks", "deep brain stimulation",
            "neuroprosthetics", "cognitive neuroscience", "working memory",
            "attention networks", "P300", "event-related potential",
            "neural oscillations", "theta rhythm", "gamma band",
            "cortical mapping", "neurofeedback", "brain atlas", "connectome",
        ],
        "title_templates": [
            "Decoding {kw1} Signals for {kw2} Control",
            "A {kw1}-Based BCI for {kw2} Rehabilitation",
            "Real-Time {kw1} Classification via {kw2}",
            "Deep Learning for {kw1} Analysis in {kw2} Paradigms",
            "Enhancing {kw2} Performance Through {kw1} Feedback",
        ],
        "abstract_templates": [
            (
                "We present a system for {kw1}-based brain-computer interface using "
                "{kw2} signals. Our pipeline employs {kw3} for artifact removal and "
                "{kw4} for feature extraction. Classification results on {kw5} datasets "
                "demonstrate high accuracy in {kw6} discrimination tasks."
            ),
            (
                "This paper explores the use of {kw1} for {kw2} in clinical BCI systems. "
                "We design a real-time {kw3} decoder that leverages {kw4} patterns. "
                "Evaluation with participants performing {kw5} tasks shows reliable "
                "{kw6} detection, paving the way for assistive neurotechnology."
            ),
        ],
    },
    "Cybersecurity & Cryptography": {
        "keywords": [
            "intrusion detection", "malware analysis", "adversarial attacks",
            "zero-day vulnerability", "network traffic analysis", "anomaly detection",
            "federated learning", "differential privacy", "homomorphic encryption",
            "post-quantum cryptography", "lattice-based cryptography", "blockchain",
            "smart contract", "phishing detection", "ransomware",
            "side-channel attacks", "secure multi-party computation",
            "access control", "threat intelligence", "vulnerability scanning",
            "digital forensics", "honeypot", "SIEM", "endpoint detection",
        ],
        "title_templates": [
            "Deep Learning for {kw1} in {kw2} Environments",
            "Robust {kw1} Against {kw2} Using {kw3}",
            "Privacy-Preserving {kw1} via {kw2}",
            "{kw1} Detection Using {kw2}: A Large-Scale Study",
            "Towards Adversarially Robust {kw1} with {kw2}",
        ],
        "abstract_templates": [
            (
                "We propose a {kw1} system that leverages {kw2} to detect {kw3} "
                "in real-time network traffic. Our model is trained on {kw4} datasets "
                "and achieves high {kw5} with low false-positive rates. We also "
                "analyze robustness against {kw6} evasion techniques."
            ),
            (
                "This paper presents a {kw1} framework built on {kw2} for protecting "
                "against {kw3}. We incorporate {kw4} to ensure privacy guarantees "
                "while maintaining detection accuracy. Experiments on {kw5} traces "
                "show that our method outperforms {kw6} baselines significantly."
            ),
        ],
    },
    "Materials Science & Nanotechnology": {
        "keywords": [
            "graphene", "carbon nanotube", "quantum dot", "nanoparticle",
            "thin film", "crystal structure", "phase transition", "superconductivity",
            "band gap", "photovoltaic", "perovskite", "polymer nanocomposite",
            "atomic force microscopy", "X-ray diffraction", "electron microscopy",
            "density functional theory", "molecular dynamics simulation",
            "self-assembly", "surface functionalization", "2D materials",
            "topological insulator", "spintronics", "metamaterial", "biomaterial",
        ],
        "title_templates": [
            "Synthesis and Characterization of {kw1}-Based {kw2} Nanostructures",
            "Enhanced {kw1} Properties via {kw2} Engineering",
            "{kw1} as a Platform for {kw2} Applications",
            "First-Principles Study of {kw1} in {kw2} Systems",
            "Scalable {kw1} Fabrication Using {kw2} Techniques",
        ],
        "abstract_templates": [
            (
                "We report the synthesis of {kw1}-based nanostructures using {kw2} "
                "methods. Structural characterization by {kw3} confirms high crystallinity. "
                "The material exhibits remarkable {kw4} properties attributed to {kw5} "
                "effects. Applications in {kw6} are demonstrated at the device level."
            ),
            (
                "This work investigates {kw1} thin films grown by {kw2} deposition. "
                "Using {kw3} simulations, we elucidate the role of {kw4} in determining "
                "{kw5} behavior. Experimental results confirm the predicted {kw6} "
                "enhancement, opening new pathways for next-generation devices."
            ),
        ],
    },
}

OUTLIER_TEMPLATES = {
    "cross_domain": [
        (
            "We apply {kw1} techniques from {domain_a} to problems in {domain_b}. "
            "This unexpected intersection reveals surprising parallels between {kw2} "
            "and {kw3}. Our results suggest that methods developed for {kw4} can be "
            "repurposed to address challenges in {kw5}, yielding novel insights."
        ),
        (
            "This speculative paper explores the conceptual links between {domain_a} "
            "and {domain_b}. We hypothesize that {kw1} from {domain_a} can inform "
            "{kw2} in {domain_b}. Preliminary experiments mixing {kw3} and {kw4} "
            "produce intriguing but inconclusive {kw5} results."
        ),
    ],
    "noisy": [
        (
            "In this work w3 study th3 applicat1on of {kw1} t0 {kw2} probl3ms. "
            "r3sults show th4t {kw3} achieves 9x improvem3nt ov3r baselin3 m3thods. "
            "furth3rmore, {kw4} and {kw5} ar3 combin3d in nov3l fram3work. "
            "conclus1on: {kw6} is import4nt."
        ),
        (
            "We present: {kw1}. Also {kw2}. The system uses {kw3}. "
            "Evaluation metrics: undefined. Dataset: proprietary. "
            "Comparison: none. Conclusion: {kw4} is better than {kw5}. "
            "Future work: everything. References: see appendix (missing)."
        ),
    ],
    "rare": [
        (
            "We explore the highly niche intersection of {kw1} and medieval manuscript "
            "digitization. Our {kw2} pipeline processes illuminated codices and applies "
            "{kw3} to recover lost pigment information. This rare application domain "
            "presents unique {kw4} challenges not addressed in mainstream literature."
        ),
        (
            "This paper investigates {kw1} for ultra-low frequency atmospheric Schumann "
            "resonance prediction using {kw2}. The dataset consists of {kw3} measurements "
            "collected from remote geomagnetic observatories. Applications to {kw4} "
            "are discussed in the context of space weather forecasting."
        ),
    ],
}


# ──────────────────────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────────────────────

def _sample_abstract(domain_name: str, kws: list[str]) -> str:
    domain = DOMAINS[domain_name]
    template = random.choice(domain["abstract_templates"])
    sampled = random.sample(kws, min(6, len(kws)))
    filled = template.format(
        kw1=sampled[0],
        kw2=sampled[1],
        kw3=sampled[2] if len(sampled) > 2 else sampled[0],
        kw4=sampled[3] if len(sampled) > 3 else sampled[1],
        kw5=sampled[4] if len(sampled) > 4 else sampled[2],
        kw6=sampled[5] if len(sampled) > 5 else sampled[0],
    )
    return filled


def _sample_title(domain_name: str, kws: list[str]) -> str:
    domain = DOMAINS[domain_name]
    template = random.choice(domain["title_templates"])
    sampled = random.sample(kws, min(3, len(kws)))
    try:
        return template.format(
            kw1=sampled[0].title(),
            kw2=sampled[1].title(),
            kw3=sampled[2].title() if len(sampled) > 2 else sampled[0].title(),
        )
    except KeyError:
        return template.format(kw1=sampled[0].title(), kw2=sampled[1].title())


def generate_normal_paper(domain_name: str, year: int) -> dict:
    kws = DOMAINS[domain_name]["keywords"]
    title = _sample_title(domain_name, kws)
    abstract = _sample_abstract(domain_name, kws)
    text = f"{title}. {abstract}"
    return {
        "paper_id": str(uuid.uuid4())[:8],
        "title": title,
        "year": year,
        "text": text,
        "domain": domain_name,
        "label_type": "normal",
    }


def generate_outlier_paper(outlier_type: str, year: int) -> dict:
    domain_names = list(DOMAINS.keys())
    domain_a, domain_b = random.sample(domain_names, 2)
    kws_a = DOMAINS[domain_a]["keywords"]
    kws_b = DOMAINS[domain_b]["keywords"]
    all_kws = kws_a + kws_b
    template_str = random.choice(OUTLIER_TEMPLATES[outlier_type])

    sampled = random.sample(all_kws, min(6, len(all_kws)))
    try:
        abstract = template_str.format(
            kw1=sampled[0], kw2=sampled[1], kw3=sampled[2],
            kw4=sampled[3], kw5=sampled[4], kw6=sampled[5],
            domain_a=domain_a, domain_b=domain_b,
        )
    except (KeyError, IndexError):
        abstract = template_str.format(
            kw1=sampled[0], kw2=sampled[1], kw3=sampled[2],
            kw4=sampled[3], kw5=sampled[4], kw6=sampled[0],
            domain_a=domain_a, domain_b=domain_b,
        )

    title = f"[{outlier_type.replace('_', ' ').title()}] {sampled[0].title()} meets {sampled[1].title()}"
    text = f"{title}. {abstract}"
    return {
        "paper_id": str(uuid.uuid4())[:8],
        "title": title,
        "year": year,
        "text": text,
        "domain": f"outlier_{outlier_type}",
        "label_type": "outlier",
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_dataset(
    total_papers: int = 1200,
    outlier_ratio: float = 0.15,
    year_range: tuple = (2015, 2024),
    output_path: str = "data/research_papers.csv",
) -> pd.DataFrame:
    records = []
    n_outliers = int(total_papers * outlier_ratio)
    n_normal = total_papers - n_outliers

    domain_names = list(DOMAINS.keys())
    papers_per_domain = n_normal // len(domain_names)

    print(f"Generating {n_normal} normal papers across {len(domain_names)} domains...")
    for domain_name in domain_names:
        for _ in range(papers_per_domain):
            year = random.randint(*year_range)
            records.append(generate_normal_paper(domain_name, year))

    # Fill up remainder
    while len(records) < n_normal:
        domain_name = random.choice(domain_names)
        year = random.randint(*year_range)
        records.append(generate_normal_paper(domain_name, year))

    print(f"Generating {n_outliers} outlier papers...")
    outlier_types = ["cross_domain", "noisy", "rare"]
    for i in range(n_outliers):
        outlier_type = outlier_types[i % len(outlier_types)]
        year = random.randint(*year_range)
        records.append(generate_outlier_paper(outlier_type, year))

    random.shuffle(records)
    df = pd.DataFrame(records)
    df = df.reset_index(drop=True)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n✅ Dataset saved → {output_path}")
    print(f"   Total papers : {len(df)}")
    print(f"   Normal       : {(df['label_type'] == 'normal').sum()}")
    print(f"   Outliers     : {(df['label_type'] == 'outlier').sum()}")
    print(f"   Year range   : {df['year'].min()} – {df['year'].max()}")
    return df


if __name__ == "__main__":
    generate_dataset()
