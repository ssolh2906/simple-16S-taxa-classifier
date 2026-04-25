# Research Strategy: Hierarchy-Aware 16S Taxonomy Classifier

작성일: 2026-04-25
최종수정: 2026-04-25
작성자: Solhee Tucker (advisor session 정리본)
프로젝트: simple-16S-taxa-classifier

---

## 🚀 Pilot Plan — 2026년 5월 목표

### Scope (제한 사항)

| 항목 | Pilot (5월) | Full study (6월~) |
|---|---|---|
| 분류군 | **Bacteria only** | Bacteria + Archaea |
| 목표 Phase | **Phase 1 → Phase 4** | Phase 5, 6 추가 |
| 보고서 | 구현 완료 후 Preliminary 보고서 작성 | Manuscript |

### 5월 구현 목표 (Phase 1–4)

1. **Phase 1** — SILVA 138.1에서 Bacteria만 필터링, cluster-based train/val/test split 완료
2. **Phase 2** — 8-mer feature matrix 생성 (sparse `.npz`)
3. **Phase 3** — Flat NB baseline 학습 및 평가 (ablation reference)
4. **Phase 4** — Hierarchical NB (Stage 1 family → Stage 2 genus, OOF soft label) 학습 및 ablation 비교

### Preliminary 보고서 계획 (구현 완료 후 작성)

보고서에 포함될 내용:

- **Methods**: Data filtering, cluster split, k-mer feature, Flat NB, Hierarchical NB (cascade 구조, OOF 처리) 요약
- **Results (정량)**: Family accuracy, genus accuracy, macro-F1, top-5 accuracy — Flat NB vs Hierarchical NB 비교 table
- **Results (정성)**: Per-family error analysis — hierarchy가 특히 도움 된/안 된 family 케이스
- **Confidence calibration**: predict_proba calibration curve 비교
- **Discussion**: Soft label의 효과 (hard vs soft ablation), Bacteria-only 결과가 full scope 확장으로 이어지는 근거
- **Limitations & next steps**: External baseline (RDP, IDTAXA) 비교는 6월 이후 / Archaea 추가 / Zymo mock community test

> **Note**: External baseline (Phase 5) 및 realistic test (Phase 6)는 6월 이후로 미룸. Preliminary 보고서는 Pilot (Phases 1–4) 결과만으로 작성.

---

## 0. TL;DR

- **Main method**: k-mer + Naive Bayes 기반 hierarchical classifier. Stage 1에서 family를 예측하고, Stage 2에서 family **soft probability vector**를 k-mer feature와 concat해서 genus를 예측.
- **Ablation baseline (직접 구현)**: 같은 아키텍처의 flat classifier (k-mer → genus 직접).
- **External baselines (그대로 사용, 수정 X)**: RDP Classifier, IDTAXA. RDP가 이미 Bayesian이라 "Bayesian baseline" 자리를 그대로 차지.
- **NN 안 씀**: 단순한 모델이 잘 되면 굳이 복잡도 올릴 이유 없음. RDP가 20년째 표준인 이유. 추후 NN 비교는 future work로 미룸.
- **Research niche**: PubMed에서 "hierarchy-aware 16S taxonomy assignment" 직접 paper가 거의 없음 (2026-04 기준). Phylo-Spec, IDTAXA와 차별점 articulate 필요.

---

## 1. 연구 흐름 (Project Flow)

### Problem
기존 16S taxonomy classifier는 species/genus를 우선 예측하고 상위 rank를 그 결과에서 derive. 하위 rank가 틀리면 상위가 자동으로 "unknown"이 되거나 잘못됨. Long-read Nanopore처럼 error rate이 높은 platform에서는 이 문제가 더 심각.

### Hypothesis
상위 rank (family)는 진화적으로 더 보존되어 있어 sequence 차이가 더 뚜렷함 → 상위부터 분류하고 그 정보를 하위 분류에 prior처럼 사용하면 정확도와 robustness가 올라간다.

### Method (simplified due to data constraint)
원래 Project Foundation에서 genus → species였으나, SILVA 138.1 reference가 genus까지만 정의되어 있어 **family → genus**로 pivot. Hypothesis는 동일하게 유지됨.

```
Stage 1:  sequence  →  k-mer counts  →  NB_family       →  P(family | seq)
Stage 2:  [k-mer counts || P(family)]  →  NB_genus       →  P(genus | seq, family_evidence)
```

### Validation strategy (3 layers)
1. **Ablation**: Flat NB (genus 직접) vs Hierarchical NB (위 구조). 같은 feature, 같은 classifier family — hierarchy의 효과만 isolate.
2. **External SOTA**: RDP Classifier, IDTAXA를 그대로 돌려서 같은 test set에 metric 비교.
3. **Realistic test**: ZymoBIOMICS mock community (long-read Nanopore 포함). Project Foundation에 명시된 benchmark.

### Deliverable
- Working Python pipeline (k-mer counter + NB pipeline + evaluation)
- Quantitative comparison table
- Manuscript-ready figures (confusion at family/genus level, hF1, calibration curves)

---

## 2. TODO — Step-by-Step

상태 표기: `[ ]` 미시작 / `[~]` 진행중 / `[x]` 완료

### Phase 0. 환경 정비 & 기존 분석 마무리

- [x] SILVA 138.1 raw data 분석 (`notes/fastq_file_analysis.ipynb`, `notes/taxatxt_analysis.ipynb`)
- [~] FASTA + tax tree merge (`notes/merge_data.ipynb`) — case 3 join 검증 완료. final merged dataframe 저장 필요.
- [ ] Project Foundation 문서 업데이트: "genus → species" 표현을 "family → genus"로 수정 (데이터 한계 명시)
- [ ] `requirements.txt` 또는 `environment.yml` 작성 (numpy, scipy, pandas, scikit-learn, biopython, vsearch CLI 의존성 등)

### Phase 1. 데이터 준비 (가장 중요 — 여기서 망하면 결과 전체가 거짓말)

- [ ] **Scope 결정**: Bacteria만 vs Bacteria+Archaea vs 3 domains 모두. 추천: Bacteria + Archaea (Eukaryota는 lineage 깊이가 달라서 NB에 noise).
- [ ] **Taxonomy filtering**: family와 genus 둘 다 명확히 라벨된 sequence만 keep. SILVA에서 일부는 "uncultured", "unclassified" 같은 placeholder가 있음 — 이거 제외.
- [ ] **Class size filter**: 최소 N개 sequence 보유한 genus만 (추천: N≥10). Long tail은 별도 분석 또는 제외.
- [ ] **Sequence identity clustering**: `vsearch --cluster_fast` 또는 `cd-hit`로 95% identity (보수적이면 90%) cluster 생성. Cluster 단위 ID 부여.
- [ ] **Train/Val/Test split**: cluster ID 기준 stratified split (70/15/15). Genus level에서 stratify 시도, 안 되는 작은 class는 random fallback. **Sequence 단위 split 절대 금지.**
- [ ] Split 결과 저장 (parquet/csv) — reproducibility를 위해 fixed seed.
- [ ] Sanity check: train과 test의 genus 집합 overlap 확인. Test에만 있는 genus는 평가 시 "unknown" 처리.

### Phase 2. Feature engineering

- [ ] k-mer counter 구현 (Python). 8-mer 기본 (RDP 표준). Sparse `csr_matrix` output.
- [ ] Reverse complement 처리 결정 (16S amplicon은 둘 중 하나로 통일하는 경우가 일반적; SILVA reference는 sense strand).
- [ ] Ambiguity code (N, R, Y, ...) 처리: skip 또는 expand. 추천: 해당 k-mer skip (간단하고 표준적).
- [ ] k-mer matrix를 train/val/test 각각 생성 후 저장 (`.npz`).
- [ ] Sanity: 빈도 분포 plot, sparsity 확인.

### Phase 3. Flat baseline (ablation reference)

- [ ] `MultinomialNB(alpha=...)` (sklearn) 학습: k-mer matrix → genus label.
- [ ] Validation set으로 alpha (Laplace smoothing) tune. Grid: [0.001, 0.01, 0.1, 1].
- [ ] Test set evaluation: family accuracy (genus 예측에서 family 추출), genus accuracy, macro-F1, hF1, top-k accuracy, confusion matrix.
- [ ] Confidence (predict_proba max) calibration curve.
- [ ] **결과 저장**: predictions.parquet, metrics.json, plots/.

### Phase 4. Hierarchical model (your method)

- [ ] **Stage 1 family classifier 학습** (전체 train set 사용).
- [ ] **OOF family predictions for stage 2 input**: `sklearn.model_selection.cross_val_predict(method='predict_proba', cv=5)` 으로 train set에 대해 family soft prob 생성. **이 단계 빼면 stage 2가 overfit.**
- [ ] Stage 2 input matrix: `hstack([kmer_train, oof_family_proba])`.
- [ ] **Stage 2 genus classifier 학습**.
- [ ] **Inference pipeline**: test set에서는 stage 1 (전체 train으로 학습된 final model)으로 family proba 생성 후 stage 2 input에 concat → genus 예측.
- [ ] Test set evaluation: 위와 동일한 metric set.
- [ ] **Hard label vs soft label ablation**: stage 1 output을 argmax (one-hot)으로 줬을 때와 비교 — soft label의 효과 검증.

### Phase 5. External baselines

- [ ] RDP Classifier 설치 (Java jar). SILVA training set은 자체 제공 또는 SILVA에서 generate.
- [ ] 같은 test set으로 RDP 실행, family/genus level prediction과 bootstrap confidence 추출.
- [ ] DECIPHER 설치 (R/Bioconductor) → IDTAXA 학습 및 같은 test set 실행.
- [ ] (Optional) QIIME2 classify-sklearn 또는 DADA2 assignTaxonomy.
- [ ] 결과를 동일 metric으로 변환해서 비교 table 작성.

### Phase 6. Realistic external test

- [ ] ZymoBIOMICS Microbial Community 16S Nanopore data 다운로드 (Project Foundation 링크 참고: epi2me.nanoporetech.com).
- [ ] Mock community ground truth (각 genus의 expected 비율)와 모델 예측 비교.
- [ ] 모든 method (flat NB, hierarchical NB, RDP, IDTAXA) 동일 input에 대해 실행.
- [ ] Long-read error rate가 model에 미치는 영향 분석 — read를 quality bin으로 나눠서 accuracy 비교.

### Phase 7. 분석 & writing

- [ ] **Hierarchical F1 (hF1)** 계산 함수 구현 (Silla & Freitas 2011 정의).
- [ ] Per-family error analysis: 어떤 family에서 hierarchical method가 특히 도움 되는지/안 되는지.
- [ ] Calibration analysis: hierarchical method의 confidence가 더 well-calibrated인지.
- [ ] Figures: ablation bar chart, per-rank accuracy comparison, confusion matrix heatmap, calibration curves, mock community Sankey.
- [ ] Method section draft, related work section (Phylo-Spec, IDTAXA, RDP, HFTC, DSNetax 차별점).

---

## 3. 주의할 점 (Pitfalls — reviewer가 반드시 찌를 곳)

### 3.1 Data leakage via sequence similarity
SILVA NR99는 99% identity로 dereplicate되어 있을 뿐 — 95~99% 사이의 거의 동일한 sequence가 train과 test에 나뉘면 accuracy가 비현실적으로 높아짐. **반드시 cluster 단위 split** (95% 또는 90% identity).

### 3.2 Stage 2 학습 시 OOF prediction
Stage 1을 전체 train으로 학습하고 그 prediction을 stage 2 input에 그대로 붙이면, stage 1이 자기 학습 데이터에 대해 비현실적으로 정확한 prediction을 내고 stage 2가 그걸 학습 → test time에 stage 1의 실제 error rate에 무너짐. `cross_val_predict`로 OOF를 만들어 사용.

### 3.3 Class imbalance / long tail
SILVA 138.1에 genus ~9119개. 대부분 sequence 수가 매우 적음. 최소 N 기준 (예: N≥10) 으로 cutoff. Macro-F1과 micro-accuracy 둘 다 report (long tail에 대한 robustness가 다르게 보임).

### 3.4 Hard label vs soft label
Hard family label (one-hot)을 stage 2에 주면 family 틀리면 genus 자동 틀림 (error propagation). 반드시 **soft probability vector** 사용. Ablation으로 hard vs soft 비교 권장.

### 3.5 Confidence calibration
RDP가 strong한 이유 중 하나가 bootstrap-based well-calibrated confidence. 본인 NB의 `predict_proba`는 종종 overconfident — calibration plot으로 비교해야 함. Isotonic regression 또는 Platt scaling으로 후처리 옵션 검토.

### 3.6 Reference DB version pinning
SILVA 138.1로 시작했으면 끝까지 138.1만 사용. Mid-project에 release 바꾸면 모든 결과 무효화. RDP/IDTAXA도 동일 버전으로 학습/테스트.

### 3.7 16S region 일관성
SILVA SSURef_NR99는 full-length 16S. Zymo Nanopore data도 full-length 가능. 만약 추가 short-read benchmark (Illumina V3-V4 등)을 쓰려면 region 일관성 맞춰야 함 (training reference도 해당 region으로 trim).

### 3.8 "Bayesian"의 정의 혼선
Project Foundation에서 "Bayesian Hierarchical Inference"라고 썼는데, 본 method는 엄밀히 말하면 **k-mer Multinomial NB의 cascade with soft labels**. Full Bayesian (posterior with proper prior) 아님. Manuscript에서 표현 정확히: "hierarchical Naive Bayes with cascaded soft posterior" 같은 식.

### 3.9 RDP와의 fair comparison
RDP의 bootstrap confidence는 학습 데이터의 sub-sampling에서 옴. 본인 NB의 `predict_proba`와 직접 비교가 어려움. 둘 다 "confidence threshold에 따른 abstention rate"로 비교하면 fair.

### 3.10 Computational cost
8-mer = 65,536 차원. Sequence 50만 개 × 65K sparse matrix는 sparse로도 ~수 GB. CPU NB 학습은 빠르지만 cross_val_predict + 9000+ class면 시간 걸림. 메모리/시간 모니터링 필요.

---

## 4. 찾아볼 논문 (우선순위 순)

### 4.1 필수 reading (foundational, must-read)

| # | Authors / Year | Title | Why |
|---|---|---|---|
| 1 | **Wang et al. 2007** | Naive Bayesian Classifier for Rapid Assignment of rRNA Sequences | RDP 원논문. k-mer + NB 방법론 거의 그대로 차용. 모든 16S taxonomy 논문이 인용. AEM 73(16):5261. |
| 2 | **Murali, Bhattacharya, Wright 2018** | IDTAXA: a novel approach for accurate taxonomic classification of microbiome sequences | Microbiome 6:140. 본인 컨셉과 가장 가까운 기존 method — 차별점 articulate 필수. |
| 3 | **Edgar 2016** | SINTAX: a simple non-Bayesian taxonomy classifier for 16S and ITS sequences | bioRxiv. 간단한 baseline. |
| 4 | **Silla & Freitas 2011** | A survey of hierarchical classification across different application domains | Data Mining and Knowledge Discovery 22:31. LCPN, LCL, global classifier 용어 출처. **본인 method를 LCL의 변형으로 position 가능.** |

### 4.2 PubMed 최신 검색 결과 (2024-2026)

본인 niche 검증을 위해 직접 search한 결과 중 의미 있는 것:

| PMID | Year | Title | 본인 연구와 관계 |
|---|---|---|---|
| 41283667 | 2025 | **Phylo-Spec**: phylogeny-fusion deep learning model advances microbiome status identification | Phylogeny-driven DL, virtual nodes for unclassified species. **단, application은 disease classification이지 taxonomy assignment 아님.** Method 아이디어만 참고. |
| 41388245 | 2025 | **NaMeco** — Nanopore full-length 16S rRNA gene reads clustering and annotation | Nanopore에서 "high error rate으로 인해 genus level이 한계"라고 명시 — 본인 motivation 강화 인용. |
| 41443199 | 2026 | **MMonitor** for real-time monitoring of microbial communities using long reads | Nanopore real-time pipeline. Tool comparison context. |
| 41418718 | 2026 | From 16S rRNA to deep learning: Evolution of computational approaches in human microbiome studies | Review. Related work intro에서 인용 가능. |
| 38902329 | 2024 | **ANNA16**: Deep learning for predicting 16S rRNA gene copy number | Different application (copy number)이지만 sequence-based DL 예시. |
| 41852396 | 2025 | DNA extraction techniques and sequencing approaches on microbial community profiling accuracy | ZymoBIOMICS 사용한 long-read benchmark study — Phase 6 참고. |
| 20113515 | 2010 | Slabbinck et al., FAME-based bacterial classification with phylogenetic learning | 오래됐지만 hierarchical / phylogenetic supervised classification framework — historical baseline. |

**Critical 발견**: "Hierarchy-aware 16S taxonomy assignment (NOT disease classification)"으로 직접 publish된 최신 논문이 PubMed에 거의 없음. 본인 연구의 niche가 열려있음. 단 **Phylo-Spec과 IDTAXA와 차별점 명시 필수**.

### 4.3 업로드된 PDF 4편 (related work section)

프로젝트 폴더에 있는 (아직 같이 안 읽음):
- `17 HFTC Hirarchial fungal taxonomic.pdf`
- `18 DeepSANet DL Hierarchical geographical classification.pdf`
- `19 Hierarchical clustering-based coarse to fine classification framework for microbial protein.pdf`
- `20 DSNetax.pdf`

이들 정독 시 확인할 것:
1. Error propagation을 어떻게 다루는지 (hard label인지 soft인지)
2. 어떤 baseline과 비교하는지 (RDP를 비교하는지)
3. Evaluation metric은 무엇인지 (hF1을 쓰는지)
4. 본인 method와 차별점은 무엇인지

### 4.4 추가로 찾아볼 (Google Scholar / bioRxiv 권장)

PubMed에는 잘 안 잡히는 deep learning DNA model 계열:
- **DNABERT, DNABERT-2, DNABERT-S** — sequence representation
- **BERTax** — taxonomic classification with transformer
- **MetaBERTa** — metagenomic BERT variants
- **HyenaDNA** — long-context DNA model

Hierarchical classification 일반론 (NN을 안 쓰더라도 framing에 필요):
- **Wehrmann, Cerri, Barros 2018** — Hierarchical Multi-Label Classification Networks (HMCN)
- **Cesa-Bianchi et al. 2006** — Hierarchical classification: combining Bayes with SVM
- **Vens et al. 2008** — Decision trees for hierarchical multi-label classification

키워드 조합:
- `hierarchical classification 16S rRNA -disease`
- `cascade classifier metagenomics`
- `soft label hierarchical taxonomy`
- `BERTax 16S`
- `confidence calibration taxonomy classifier`
- `RDP classifier benchmark Nanopore`

---

## 5. Open questions / 결정 필요 사항

다음 phase 가기 전에 결정하거나 sensitivity test 해야 할 것:

| 결정 사항 | 후보 | 추천 default |
|---|---|---|
| k-mer size | 6, 7, 8 | 8 (RDP 표준) |
| Classifier | MultinomialNB, ComplementNB, LogisticRegression | MultinomialNB로 시작 |
| Cluster identity threshold | 80%, 90%, 95% | 95% (결과 보고 90%도 시도) |
| Min sequence per genus | 5, 10, 20 | 10 |
| Reference scope | Bacteria, Bac+Arc, all 3 | Bacteria+Archaea |
| Smoothing alpha | 0.001 ~ 1 | grid search on val |
| RC strand handling | sense only, both | sense only (SILVA 표준) |
| Ambiguity codes | skip, expand | skip k-mer with N |

---

## 6. 향후 (논문 이후) 가능한 확장

- NN 비교 (DNABERT-style 또는 1D-CNN). 본 phase에서는 future work.
- Species-level까지 확장 (다른 reference DB로, 예: GTDB).
- Hierarchical loss를 명시적으로 정의한 NN 구현 (Wehrmann 2018 HMCN style).
- Phylogeny-aware version (Phylo-Spec 영감 — virtual node for unclassified).
- Production pipeline: Nanopore live-call 통합 (MMonitor 같은 tool과 연동).

---

## 7. 다음 작업 추천 순서

1. **업로드한 PDF 4편 정독** → related work에서의 본인 위치 명확화 (Phase 0과 동시에 가능)
2. **Phase 0 마무리** (merge data 저장, foundation 문서 업데이트)
3. **Phase 1 데이터 준비** — vsearch cluster + split. 여기 실수하면 나중에 다 무효.
4. **Phase 2 + 3** flat baseline까지. 일주일 안에 첫 metric 나올 수 있음.
5. **중간 review** — flat NB의 family/genus accuracy가 RDP 논문에 보고된 수준 근처면 진행. 너무 낮으면 데이터/feature 점검.
6. **Phase 4 hierarchical model** + **Phase 5 external baselines** 병렬.
7. **Phase 6 Zymo** (final test).
8. **Phase 7 분석 & writing**.

---

## Sources (PubMed 검색 결과 직접 참조)

- [Phylo-Spec (Zhang et al. 2025)](https://pubmed.ncbi.nlm.nih.gov/41283667/)
- [NaMeco (Yergaliyev et al. 2025)](https://pubmed.ncbi.nlm.nih.gov/41388245/)
- [MMonitor (Lucas et al. 2026)](https://pubmed.ncbi.nlm.nih.gov/41443199/)
- [ANNA16 (Miao et al. 2024)](https://pubmed.ncbi.nlm.nih.gov/38902329/)
- [Microbiome computational review (Dwivedi et al. 2026)](https://pubmed.ncbi.nlm.nih.gov/41418718/)
- [Slabbinck et al. 2010 phylogenetic learning](https://pubmed.ncbi.nlm.nih.gov/20113515/)
- [DNA extraction long-read benchmark (Zoruk et al. 2025)](https://pubmed.ncbi.nlm.nih.gov/41852396/)
