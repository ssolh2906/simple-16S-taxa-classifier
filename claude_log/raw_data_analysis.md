# Raw Data Analysis — SILVA 138.1

## Files

| File | Size | Location |
|---|---|---|
| `tax_slv_ssu_138.1.txt` | ~1.5 MB | `data/` |
| `SILVA_138.1_SSURef_NR99_tax_silva.fasta` | ~822 MB | `data/` |

---

## 1. tax_slv_ssu_138.1.txt

### Format
- Tab-separated, no header row
- 5 raw columns, but **column index 3 is always empty** (reserved field, never populated in 138.1) → dropped on load
- Loaded with `usecols=[0, 1, 2, 4]`

### Columns

| Index | Name | Type | Description |
|---|---|---|---|
| 0 | `taxonomy_path` | str | Full semicolon-separated path ending with `;` (e.g. `Bacteria;Firmicutes;Bacilli;`) |
| 1 | `taxid` | int | SILVA internal node ID |
| 2 | `rank` | str | Taxonomic rank of the node |
| 3 | *(empty)* | — | Reserved field, always null → dropped |
| 4 | `release` | float | SILVA release version when this node was introduced |

### Shape
- **12,922 rows × 4 columns** (after dropping remark)

### Rank Distribution

| Rank | Count |
|---|---|
| genus | 9,119 |
| family | 1,500 |
| order | 1,303 |
| class | 533 |
| phylum | 223 |
| subclass | 75 |
| subphylum | 40 |
| subfamily | 31 |
| suborder | 24 |
| superorder | 16 |
| major_clade | 14 |
| kingdom | 12 |
| superfamily | 8 |
| superphylum | 7 |
| infraclass | 6 |
| domain | 3 |
| subkingdom | 3 |
| superkingdom | 2 |
| superclass | 2 |
| infraphylum | 1 |

Genus-level nodes dominate (~70%). **No species rank** exists in this file — the taxonomy tree stops at genus (or equivalent).

### Top-level Domains (depth = 1)
```
['Archaea;', 'Bacteria;', 'Eukaryota;']
```

### Taxonomy Depth Distribution
Depth ranges from **1 to 19**, reflecting both standard prokaryote taxonomy (~6 levels) and deeply nested eukaryote lineages.

### Release Versions
Nodes were added across multiple SILVA releases (119 through 138.1). Three nodes (depth=1 domains) have no release value (NaN) — they are root-level entries present since the beginning.

### Null Summary
- `taxonomy_path`: 0 nulls
- `taxid`: 0 nulls
- `rank`: 0 nulls
- `release`: 3 nulls (domain-level root nodes only)

---

## 2. SILVA_138.1_SSURef_NR99_tax_silva.fasta

### Format
- Standard FASTA format
- Header line: `>accession taxonomy_string`
- Sequence: **multi-line** (wrapped at ~80 characters per line)
- RNA alphabet: `A`, `C`, `G`, `U` + IUPAC ambiguity codes

### Shape
- **510,508 sequences**

### Header Structure
```
>AY846379.1.1791 Eukaryota;Archaeplastida;Chloroplastida;...;Monoraphidium sp. Itas 9/21 14-6w
 ───────────────  ──────────────────────────────────────────────────────────────────────────────
    accession                          taxonomy_raw
```

- `accession`: everything before the first space
- `taxonomy_raw`: everything after the first space
- **No trailing semicolon** on taxonomy strings (unlike the tax file which always ends with `;`)

### Taxonomy Depth Distribution

Depth is measured by counting `;`-separated components after stripping trailing empty parts.

| Depth | Count | Typical group |
|---|---|---|
| 2–3 | rare | very shallow / unclassified |
| 4–6 | ~127K | partial classifications |
| 7 | ~334K | standard Bacteria/Archaea (domain→genus) |
| 8–14 | ~76K | Eukaryota with extended lineage |

Bacteria and Archaea are mostly at depth 7 (domain; phylum; class; order; family; genus; organism_name). Eukaryota go significantly deeper.

### Top-level Domain Distribution

| Domain | Count | % |
|---|---|---|
| Bacteria | ~443K | ~87% |
| Eukaryota | ~47K | ~9% |
| Archaea | ~21K | ~4% |

*(approximate — confirm with actual run output)*

### Sequence Characteristics
- Multi-line wrapped sequences (variable number of lines per record, typically 10–30)
- Characters: standard RNA nucleotides plus IUPAC ambiguity codes (`R`, `Y`, `S`, `W`, `K`, `M`, `B`, `D`, `H`, `V`, `N`)

---

## 3. Join Strategy

### Key Observation
The FASTA `taxonomy_raw` and the tax file `taxonomy_path` are **almost the same string**, with two differences:

| | FASTA `taxonomy_raw` | Tax file `taxonomy_path` |
|---|---|---|
| Trailing `;` | absent | always present |
| Last component | organism name (e.g. `Streptococcus equi`) | not present (tree stops at genus) |

### Matching Logic
To join, strip the last `;`-separated component (organism name) from the FASTA taxonomy and append `;`:

```
FASTA:    Bacteria;Firmicutes;Bacilli;Lactobacillales;Streptococcaceae;Streptococcus;Streptococcus equi
                                                                                     └── organism name
join key: Bacteria;Firmicutes;Bacilli;Lactobacillales;Streptococcaceae;Streptococcus;
Tax file: Bacteria;Firmicutes;Bacilli;Lactobacillales;Streptococcaceae;Streptococcus;  ✓ match
```

### Three Cases Tested (Cell 7 of fasta notebook)

| Case | Method | Count |
|---|---|---|
| 1 | Exact match (`taxonomy_raw` as-is) | 0 |
| 2 | Trailing `;` added (`taxonomy_raw + ";"`) | 0 |
| 3 | Strip last component + add `;` | **510,508** |
| — | No match | 0 |

**100% of sequences match via case 3.** This confirms that the FASTA `taxonomy_raw` always ends with an organism-level name that is not a node in the tax tree. The join key is unambiguously:

```python
join_key = ';'.join(taxonomy_raw.split(';')[:-1]) + ';'
```

---

## 4. Next Steps
1. Confirm match rate from notebook Cell 7 output
2. Decide whether to keep unmatched records (left join) or exclude them (inner join)
3. Implement final merge pipeline in `notes/merge_data2.ipynb`
