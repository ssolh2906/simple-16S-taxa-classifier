# simple-16S-taxa-classifier

Hierarchy-aware 16S rRNA taxonomy classifier using cascaded Multinomial Naive Bayes.  
Compares a **flat** classifier (k-mer → genus) against a **hierarchical** one (k-mer → family → genus).

```
Flat NB:         score(g) = log P(x|g) + log P(g)
Hierarchical NB: score(g) = log P(x|g) + log P(g|f_g) + log P(f_g|x)
```

**Data**: SILVA 138.1 SSURef NR99, Bacteria only — 301,793 sequences · 1,967 genera · 485 families.

---

## Data Flow

```
SILVA 138.1 (FASTA + taxonomy tree)
        │
        ▼
[01-02] Exploratory analysis
        │
        ▼
[03] merge_data          → data/processed/merged_df.pkl
        │                  (510,508 seq, FASTA joined with taxonomy tree)
        ▼
[04] data_prep           → data/processed/pilot_bacteria.pkl
        │                  (Bacteria only, genus/family labels, min 10 seq/genus)
        ▼
[05] cluster_split       → data/processed/splits.parquet
        │                  (VSEARCH 95% identity, cluster-level 70/15/15 split)
        ▼
[06] kmer_features       → data/processed/X_{train,val,test}.npz
        │                                  y_{train,val,test}.npz
        │                                  vectorizer.pkl
        │                                  label_encoders.pkl
        ▼
[07] flat_nb             → data/results/flat_nb_val_{predictions,metrics}.npz/.json
[08] hierarchical_nb     → data/results/hierarchical_nb_val_{predictions,metrics}.npz/.json
        │
        ▼
[09] evaluation          → comparison table, figures
```

---

## Repository Structure

```
data/
  raw/
    SILVA_138.1_SSURef_NR99_tax_silva.fasta   # 510,508 full-length 16S sequences (RNA)
    tax_slv_ssu_138.1.txt                     # SILVA taxonomy tree (tab-separated)
  processed/
    merged_df.pkl           # FASTA + taxonomy merged (510,508 rows)
    pilot_bacteria.pkl      # Filtered, cleaned dataset (301,793 rows)
    splits.parquet          # Cluster-level train/val/test assignment
    X_{train,val,test}.npz  # 8-mer count matrices (sparse, shape: n × 65,536)
    y_{train,val,test}.npz  # Encoded genus and family labels (keys: 'genus', 'family')
    vectorizer.pkl          # Fitted CountVectorizer (k=8)
    label_encoders.pkl      # Fitted LabelEncoders (keys: 'genus', 'family')
    feature_metadata.json   # Vocabulary and preprocessing metadata
  results/
    flat_nb_model.pkl
    flat_nb_val_predictions.npz
    flat_nb_val_metrics.json
    hierarchical_nb_models.pkl
    hierarchical_nb_val_predictions.npz
    hierarchical_nb_val_metrics.json

src/
  nb_scoring.py             # Core scoring functions (get_score_NB, get_score_hierarchical_NB,
                            #   compute_log_p_genus_given_family, predict)

notes/                      # Notebooks — run in numerical order
  01_fastq_file_analysis.ipynb    # SILVA FASTA: header parsing, length dist, domain breakdown
  02_taxatxt_analysis.ipynb       # SILVA taxonomy tree: rank/depth distribution
  03_merge_data.ipynb             # Join FASTA + taxonomy tree → merged_df.pkl
  04_data_prep.ipynb              # Filter, clean, label extraction → pilot_bacteria.pkl
  05_cluster_split.ipynb          # VSEARCH clustering + split → splits.parquet
  06_kmer_features.ipynb          # 8-mer CountVectorizer → X/y .npz files
  07_flat_nb.ipynb                # Flat MultinomialNB baseline
  08_hierarchical_nb.ipynb        # Hierarchical NB (cascade)
  09_evaluation.ipynb             # Side-by-side comparison, error analysis

tools/                      # Local binaries (gitignored)
  vsearch-2.30.6-win-x86_64/     # Required by 05_cluster_split.ipynb (Windows)
literatures/                # Reference PDFs
claude_log/                 # Research strategy and session logs
```

---

## Key Design Decisions

**Cluster-based split** — VSEARCH 95% identity clusters; split at cluster level to prevent near-duplicate leakage. SILVA NR99 only de-replicates at 99%.

**8-mer features** — follows Wang et al. 2007 (RDP Classifier). Full 4^8 = 65,536 vocabulary observed in training data (no OOV).

**RNA → DNA** — SILVA sequences contain U; converted to T before k-mer extraction.

**Hierarchical prior** — `log P(g|f_g)` computed from training labels (Laplace smoothing α=1); `log P(f_g|x)` from a separate family-level NB model.

---

## Results (validation set)

| Model | Genus acc. | Family acc. |
|---|---|---|
| Flat NB | 76.16% | 97.06% |
| Hierarchical NB | **76.30%** | **97.61%** |

---

## Dependencies

Python 3.10+, numpy, scipy, pandas, scikit-learn, pyarrow  
VSEARCH 2.30.6 (for `05_cluster_split.ipynb` on Windows — see install snippet below)

```powershell
# Install VSEARCH locally under tools/ (Windows, PowerShell)
$ver = "2.30.6"; $tools = Join-Path (Get-Location) "tools"
New-Item -ItemType Directory -Force -Path $tools | Out-Null
$zip = Join-Path $tools "vsearch-$ver-win-x86_64.zip"
Invoke-WebRequest -Uri "https://github.com/torognes/vsearch/releases/download/v$ver/vsearch-$ver-win-x86_64.zip" -OutFile $zip
Expand-Archive -Path $zip -DestinationPath $tools -Force; Remove-Item $zip
```

---

## Reference

Wang Q, Garrity GM, Tiedje JM, Cole JR. (2007)  
*Naive Bayesian Classifier for Rapid Assignment of rRNA Sequences into the New Bacterial Taxonomy.*  
Applied and Environmental Microbiology 73(16):5261–5267. [doi:10.1128/AEM.00062-07](https://doi.org/10.1128/AEM.00062-07)


> Rognes T, Flouri T, Nichols B, Quince C, Mahé F. (2016)  
> **VSEARCH: a versatile open source tool for metagenomics.**  
> *PeerJ* 4:e2584. [doi:10.7717/peerj.2584](https://doi.org/10.7717/peerj.2584)

VSEARCH source: [github.com/torognes/vsearch](https://github.com/torognes/vsearch) (BSD-2-Clause / GPL-3.0).