# simple-16S-taxa-classifier

A hierarchy-aware 16S rRNA taxonomy classifier using a cascaded Naive Bayes approach.  
Stage 1 predicts **family**; Stage 2 uses the family probability vector as a prior to predict **genus**.

---

## Raw Data

**Source: SILVA 138.1 SSU Ref NR99**  
[https://www.arb-silva.de/documentation/release-1381/](https://www.arb-silva.de/documentation/release-1381/)

| File | Description | Size |
|---|---|---|
| `SILVA_138.1_SSURef_NR99_tax_silva.fasta` | Full-length 16S rRNA sequences (RNA alphabet). Header format: `>accession taxonomy;string;organism name` | 510,508 sequences |
| `tax_slv_ssu_138.1.txt` | SILVA taxonomy tree. Tab-separated: taxonomy path, taxid, rank, release version. No species level — tree ends at genus. | 12,922 nodes |

---

## Data Preparation

The full pipeline is implemented in `notes/03_merge_data.ipynb` and `notes/04_data_prep.ipynb`.

### 1. Parse & Merge
- FASTA headers are split into `accession` and `taxonomy_raw`.
- Join key: strip the trailing organism name from `taxonomy_raw` and append `;` → matches `taxonomy_path` in the tax file.
- 100% match rate across all 510,508 sequences (inner join, zero unmatched).

### 2. Bacteria filter + genus rank
- Keep rows where `taxonomy_path` starts with `Bacteria;` and `rank == 'genus'`.
- Result: **363,003 sequences**.

### 3. Extract genus / family labels
- `genus`  = last `;`-separated component of `taxonomy_path` (after stripping trailing `;`).
- `family` = second-to-last component.
- Standard Bacteria depth is 6 (`domain;phylum;class;order;family;genus`).

### 4. Remove unknown labels
Rows are dropped if genus or family contains any of the following (case-insensitive, substring match):

| Keyword | Rationale |
|---|---|
| `uncultured` | No formal taxonomy |
| `unknown family` | Placeholder label |
| `incertae sedis` | Uncertain placement |
| ` group` | Informal environmental grouping |
| ` clade` | Informal clade designation |
| ` cluster` | Informal cluster designation |
| ` lineage` | Informal lineage designation |
| `candidatus` | Provisional, not formally described |

Removed: 56,126 sequences (15.5%) → **306,877 sequences remaining**.

### 5. Minimum class size filter
- Drop genera with fewer than 10 sequences (long-tail removal).
- Removed: 1,163 genera / 5,084 sequences (1.7%).
- **Final dataset: 301,793 sequences · 1,970 genera · 485 families**

Saved to `data/processed/pilot_bacteria.pkl`.

---

## Repository Structure

```
data/
  raw/
    SILVA_138.1_SSURef_NR99_tax_silva.fasta
    tax_slv_ssu_138.1.txt
  processed/
    merged_df.pkl          # All 510,508 sequences merged with taxonomy tree
    pilot_bacteria.pkl     # Filtered Bacteria-only dataset (301,793 seq)

notes/                     # Analysis and pipeline notebooks (run in order)
literatures/               # Reference PDFs and project foundation document
claude_log/                # Research strategy and data analysis notes
```

### Notebooks

| File | Description |
|---|---|
| `01_fastq_file_analysis.ipynb` | Exploratory analysis of the SILVA FASTA file: header parsing, sequence length distribution, domain breakdown, IUPAC ambiguity code survey |
| `02_taxatxt_analysis.ipynb` | Exploratory analysis of the SILVA taxonomy tree: rank distribution, depth distribution, domain-level nodes |
| `03_merge_data.ipynb` | Parses the FASTA file, joins it with the taxonomy tree on `taxonomy_path`, validates 100% match rate, saves `merged_df.pkl` |
| `04_data_prep.ipynb` | Filters to Bacteria genus-rank sequences, extracts genus/family labels, removes unknown labels, applies minimum class-size filter, saves `pilot_bacteria.pkl` |

---

## Research Goal

Verify that a **hierarchical cascade** (family → genus) outperforms a flat genus classifier when using the same k-mer features and Naive Bayes model family.  
Key ablation: hard family label vs. soft probability vector as Stage 2 input.

See `claude_log/research_strategy.md` for the full experimental plan and pitfall notes.
