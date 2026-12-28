# Part 2: GEO rewrite experiment

Selected pages: 30.

## Design

A is the original page; B is one Gemma prompt; C is the existing agent pipeline in local-business mode. All versions use one neutral HTML template. Competitors are frozen Part 1 organic and AI Overview pages. No page was published.

## Paired results

Differences are X−Y. Each contrast uses only cells valid for both versions. Coverage divides matched cells by expected cells. Query repeats are averaged before queries; Qwen and Claude receive equal weight.

| Metric | Contrast | Eligible pages | Mean difference | 95% CI | Wilcoxon p | Holm p |
|---|---|---:|---:|---:|---:|---:|
| geo_cited_retrieved | C-A | 30 | -0.069 | -0.189 to 0.039 | 0.437 | 1.000 |
| geo_cited_retrieved | C-B | 30 | -0.036 | -0.183 to 0.103 | 0.892 | 1.000 |
| geo_cited_retrieved | B-A | 30 | -0.033 | -0.175 to 0.108 | 0.706 | 1.000 |
| geo_mentioned_retrieved | C-A | 30 | -0.006 | -0.119 to 0.100 | 0.559 | NA |
| geo_mentioned_retrieved | C-B | 30 | 0.039 | -0.092 to 0.164 | 0.352 | NA |
| geo_mentioned_retrieved | B-A | 30 | -0.044 | -0.186 to 0.086 | 0.801 | NA |
| geo_pawc_retrieved | C-A | 30 | -0.282 | -5.258 to 4.412 | 0.703 | NA |
| geo_pawc_retrieved | C-B | 30 | -2.790 | -8.425 to 2.294 | 0.885 | NA |
| geo_pawc_retrieved | B-A | 30 | 2.430 | -2.606 to 7.478 | 0.147 | NA |
| geo_pawc_share_retrieved | C-A | 22 | 0.012 | -0.015 to 0.034 | 0.063 | NA |
| geo_pawc_share_retrieved | C-B | 21 | -0.004 | -0.030 to 0.016 | 0.658 | NA |
| geo_pawc_share_retrieved | B-A | 23 | 0.018 | 0.004 to 0.032 | 0.021 | NA |
| geo_first_cite_rr_retrieved | C-A | 30 | -0.013 | -0.045 to 0.016 | 0.270 | NA |
| geo_first_cite_rr_retrieved | C-B | 30 | -0.012 | -0.042 to 0.015 | 0.711 | NA |
| geo_first_cite_rr_retrieved | B-A | 30 | -0.002 | -0.031 to 0.031 | 0.328 | NA |
| geo_first_mention_rr_retrieved | C-A | 30 | 0.010 | -0.011 to 0.031 | 0.389 | NA |
| geo_first_mention_rr_retrieved | C-B | 30 | 0.009 | -0.016 to 0.031 | 0.204 | NA |
| geo_first_mention_rr_retrieved | B-A | 30 | 0.001 | -0.023 to 0.027 | 0.931 | NA |
| geo_cited_forced | C-A | 0 | NA | NA to NA | 1.000 | NA |
| geo_cited_forced | C-B | 0 | NA | NA to NA | 1.000 | NA |
| geo_cited_forced | B-A | 0 | NA | NA to NA | 1.000 | NA |
| geo_pawc_forced | C-A | 0 | NA | NA to NA | 1.000 | NA |
| geo_pawc_forced | C-B | 0 | NA | NA to NA | 1.000 | NA |
| geo_pawc_forced | B-A | 0 | NA | NA to NA | 1.000 | NA |
| geo_pawc_share_forced | C-A | 0 | NA | NA to NA | 1.000 | NA |
| geo_pawc_share_forced | C-B | 0 | NA | NA to NA | 1.000 | NA |
| geo_pawc_share_forced | B-A | 0 | NA | NA to NA | 1.000 | NA |
| geo_first_cite_rr_forced | C-A | 0 | NA | NA to NA | 1.000 | NA |
| geo_first_cite_rr_forced | C-B | 0 | NA | NA to NA | 1.000 | NA |
| geo_first_cite_rr_forced | B-A | 0 | NA | NA to NA | 1.000 | NA |
| geo_first_mention_rr_forced | C-A | 0 | NA | NA to NA | 1.000 | NA |
| geo_first_mention_rr_forced | C-B | 0 | NA | NA to NA | 1.000 | NA |
| geo_first_mention_rr_forced | B-A | 0 | NA | NA to NA | 1.000 | NA |
| rank_rr_cross | C-A | 30 | -0.062 | -0.147 to 0.009 | 0.240 | 1.000 |
| rank_rr_cross | C-B | 30 | 0.021 | -0.057 to 0.098 | 0.609 | 1.000 |
| rank_rr_cross | B-A | 30 | -0.082 | -0.165 to -0.012 | 0.155 | 1.000 |
| rank_rr_dense | C-A | 30 | -0.079 | -0.182 to 0.018 | 0.069 | NA |
| rank_rr_dense | C-B | 30 | -0.038 | -0.151 to 0.067 | 0.695 | NA |
| rank_rr_dense | B-A | 30 | -0.041 | -0.115 to 0.034 | 0.033 | NA |
| rank_rr_bm25 | C-A | 30 | 0.020 | -0.041 to 0.092 | 0.590 | NA |
| rank_rr_bm25 | C-B | 30 | 0.070 | 0.008 to 0.147 | 0.050 | NA |
| rank_rr_bm25 | B-A | 30 | -0.050 | -0.140 to 0.040 | 0.058 | NA |
| seo_score_content | C-A | 30 | 15.000 | 11.000 to 19.000 | 0.000 | 0.000 |
| seo_score_content | C-B | 30 | 9.000 | 6.000 to 12.000 | 0.000 | 0.000 |
| seo_score_content | B-A | 30 | 6.000 | 1.333 to 10.667 | 0.016 | 0.124 |
| seo_score_all | C-A | 30 | 12.501 | 9.168 to 15.835 | 0.000 | NA |
| seo_score_all | C-B | 30 | 7.501 | 5.001 to 10.000 | 0.000 | NA |
| seo_score_all | B-A | 30 | 5.000 | 1.112 to 8.889 | 0.012 | NA |
| claims_n_rejected | C-A | 0 | NA | NA to NA | 1.000 | NA |
| claims_n_rejected | C-B | 30 | 1.067 | -0.100 to 2.733 | 0.239 | 1.000 |
| claims_n_rejected | B-A | 0 | NA | NA to NA | 1.000 | NA |
| claims_n_uncertain | C-A | 0 | NA | NA to NA | 1.000 | NA |
| claims_n_uncertain | C-B | 30 | 2.700 | 0.400 to 5.100 | 0.014 | NA |
| claims_n_uncertain | B-A | 0 | NA | NA to NA | 1.000 | NA |

Wilcoxon p values outside the fixed primary family are descriptive and unadjusted.

| Metric | Contrast | Expected pages | Eligible | Low coverage | Missing model | Mean coverage |
|---|---|---:|---:|---:|---:|---:|
| geo_cited_retrieved | C-A | 30 | 30 | 0 | 0 | 0.99 |
| geo_cited_retrieved | C-B | 30 | 30 | 0 | 0 | 1.00 |
| geo_cited_retrieved | B-A | 30 | 30 | 0 | 0 | 0.99 |
| geo_mentioned_retrieved | C-A | 30 | 30 | 0 | 0 | 0.99 |
| geo_mentioned_retrieved | C-B | 30 | 30 | 0 | 0 | 1.00 |
| geo_mentioned_retrieved | B-A | 30 | 30 | 0 | 0 | 0.99 |
| geo_pawc_retrieved | C-A | 30 | 30 | 0 | 0 | 0.99 |
| geo_pawc_retrieved | C-B | 30 | 30 | 0 | 0 | 1.00 |
| geo_pawc_retrieved | B-A | 30 | 30 | 0 | 0 | 0.99 |
| geo_pawc_share_retrieved | C-A | 30 | 22 | 8 | 0 | 0.64 |
| geo_pawc_share_retrieved | C-B | 30 | 21 | 9 | 0 | 0.61 |
| geo_pawc_share_retrieved | B-A | 30 | 23 | 7 | 0 | 0.66 |
| geo_first_cite_rr_retrieved | C-A | 30 | 30 | 0 | 0 | 0.99 |
| geo_first_cite_rr_retrieved | C-B | 30 | 30 | 0 | 0 | 1.00 |
| geo_first_cite_rr_retrieved | B-A | 30 | 30 | 0 | 0 | 0.99 |
| geo_first_mention_rr_retrieved | C-A | 30 | 30 | 0 | 0 | 0.99 |
| geo_first_mention_rr_retrieved | C-B | 30 | 30 | 0 | 0 | 1.00 |
| geo_first_mention_rr_retrieved | B-A | 30 | 30 | 0 | 0 | 0.99 |
| geo_cited_forced | C-A | 30 | 0 | 30 | 0 | 0.00 |
| geo_cited_forced | C-B | 30 | 0 | 30 | 0 | 0.00 |
| geo_cited_forced | B-A | 30 | 0 | 30 | 0 | 0.00 |
| geo_pawc_forced | C-A | 30 | 0 | 30 | 0 | 0.00 |
| geo_pawc_forced | C-B | 30 | 0 | 30 | 0 | 0.00 |
| geo_pawc_forced | B-A | 30 | 0 | 30 | 0 | 0.00 |
| geo_pawc_share_forced | C-A | 30 | 0 | 30 | 0 | 0.00 |
| geo_pawc_share_forced | C-B | 30 | 0 | 30 | 0 | 0.00 |
| geo_pawc_share_forced | B-A | 30 | 0 | 30 | 0 | 0.00 |
| geo_first_cite_rr_forced | C-A | 30 | 0 | 30 | 0 | 0.00 |
| geo_first_cite_rr_forced | C-B | 30 | 0 | 30 | 0 | 0.00 |
| geo_first_cite_rr_forced | B-A | 30 | 0 | 30 | 0 | 0.00 |
| geo_first_mention_rr_forced | C-A | 30 | 0 | 30 | 0 | 0.00 |
| geo_first_mention_rr_forced | C-B | 30 | 0 | 30 | 0 | 0.00 |
| geo_first_mention_rr_forced | B-A | 30 | 0 | 30 | 0 | 0.00 |
| rank_rr_cross | C-A | 30 | 30 | 0 | 0 | 1.00 |
| rank_rr_cross | C-B | 30 | 30 | 0 | 0 | 1.00 |
| rank_rr_cross | B-A | 30 | 30 | 0 | 0 | 1.00 |
| rank_rr_dense | C-A | 30 | 30 | 0 | 0 | 1.00 |
| rank_rr_dense | C-B | 30 | 30 | 0 | 0 | 1.00 |
| rank_rr_dense | B-A | 30 | 30 | 0 | 0 | 1.00 |
| rank_rr_bm25 | C-A | 30 | 30 | 0 | 0 | 1.00 |
| rank_rr_bm25 | C-B | 30 | 30 | 0 | 0 | 1.00 |
| rank_rr_bm25 | B-A | 30 | 30 | 0 | 0 | 1.00 |
| seo_score_content | C-A | 30 | 30 | 0 | 0 | 1.00 |
| seo_score_content | C-B | 30 | 30 | 0 | 0 | 1.00 |
| seo_score_content | B-A | 30 | 30 | 0 | 0 | 1.00 |
| seo_score_all | C-A | 30 | 30 | 0 | 0 | 1.00 |
| seo_score_all | C-B | 30 | 30 | 0 | 0 | 1.00 |
| seo_score_all | B-A | 30 | 30 | 0 | 0 | 1.00 |
| claims_n_rejected | C-A | 30 | 0 | 30 | 0 | 0.00 |
| claims_n_rejected | C-B | 30 | 30 | 0 | 0 | 1.00 |
| claims_n_rejected | B-A | 30 | 0 | 30 | 0 | 0.00 |
| claims_n_uncertain | C-A | 30 | 0 | 30 | 0 | 0.00 |
| claims_n_uncertain | C-B | 30 | 30 | 0 | 0 | 1.00 |
| claims_n_uncertain | B-A | 30 | 0 | 30 | 0 | 0.00 |

SEO scores come from the Python HTML audit. Lighthouse CLI results are skipped when unavailable or unsupported; the per-page note is in `results/seo.csv`.

Sector, wording and answer-model splits are in `results/paired_splits.csv`. The common-cell sensitivity across A, B and C is in `results/paired_triple_intersection.csv`; it uses the same cells for all three contrasts.

## Original-page text coverage

A includes extractor-only text when the HTML parser misses it. Coverage is the share of unique words in the snapshot's extracted text retained in A.

| Page | Before augmentation | Final |
|---|---:|---:|
| d7f8968a1b5d | 0.964 | 1.000 |
| 3ddc8b11e521 | 0.991 | 1.000 |
| 741e36c1c63d | 1.000 | 1.000 |
| d392842b1a72 | 1.000 | 1.000 |
| 1cf57b2ac65e | 1.000 | 1.000 |
| 4e387c868e63 | 1.000 | 1.000 |
| d99d902acb33 | 1.000 | 1.000 |
| 0dff4ad5890e | 0.870 | 1.000 |
| 146ec7586d59 | 0.996 | 1.000 |
| 811503070e2a | 0.842 | 1.000 |
| 65cb063f745e | 1.000 | 1.000 |
| 608320f3f400 | 1.000 | 1.000 |
| 739e484591e9 | 1.000 | 1.000 |
| 621fa1547075 | 1.000 | 1.000 |
| 52bb84804111 | 0.988 | 1.000 |
| 85c73cb12bf0 | 1.000 | 1.000 |
| 929cca7fbd6a | 1.000 | 1.000 |
| 0ff2c5903422 | 1.000 | 1.000 |
| b9ee184861f8 | 1.000 | 1.000 |
| 28cdb808e6ca | 0.961 | 1.000 |
| c686be48fa49 | 0.595 | 1.000 |
| 63e863b79c74 | 1.000 | 1.000 |
| f589a7f65988 | 1.000 | 1.000 |
| a0b9163d64ff | 1.000 | 1.000 |
| b9da14115261 | 1.000 | 1.000 |
| fc067dd7f0b9 | 0.989 | 1.000 |
| 4ce3d0f3a51a | 1.000 | 1.000 |
| 3a8acd3db0d1 | 1.000 | 1.000 |
| bd4e07087fcf | 0.958 | 1.000 |
| 336e261f696e | 0.979 | 1.000 |

## Version summaries

| Version | Mean cross rank | Top 3 | Top 5 | Retrieved | Cited | Mentioned |
|---|---:|---:|---:|---:|---:|---:|
| A | 3.980 | 0.431 | 0.765 | 0.765 | 0.760 | 0.497 |
| B | 4.667 | 0.343 | 0.647 | 0.706 | 0.703 | 0.418 |
| C | 5.088 | 0.294 | 0.559 | 0.667 | 0.667 | 0.467 |

## Calibration

good: 10, poor: 109, moderate: 31

| Ranker | Organic pools | Mean Spearman | Mean Kendall | Verdicts |
|---|---:|---:|---:|---|
| bm25 | 50 | -0.087 | -0.067 | good: 3, moderate: 7, poor: 40 |
| dense | 50 | 0.060 | 0.024 | good: 3, moderate: 13, poor: 34 |
| cross | 50 | 0.033 | 0.040 | good: 4, moderate: 11, poor: 35 |
Calibration is poor or could not be established for some pools; simulated rank changes should be treated cautiously.

## Factual accuracy

| Page | Version | Extraction | Rejected | Uncertain | Incomplete claims | Incomplete sections |
|---|---|---|---:|---:|---:|---:|
| 0dff4ad5890e | B | ok | 0 | 0 | 0 | 0 |
| 0dff4ad5890e | C | ok | 1 | 3 | 0 | 0 |
| 0ff2c5903422 | B | ok | 1 | 1 | 0 | 0 |
| 0ff2c5903422 | C | ok | 0 | 5 | 0 | 0 |
| 146ec7586d59 | B | ok | 0 | 0 | 0 | 0 |
| 146ec7586d59 | C | ok | 20 | 24 | 2 | 0 |
| 1cf57b2ac65e | B | ok | 0 | 28 | 18 | 0 |
| 1cf57b2ac65e | C | ok | 2 | 14 | 10 | 0 |
| 28cdb808e6ca | B | ok | 0 | 3 | 3 | 0 |
| 28cdb808e6ca | C | ok | 0 | 10 | 7 | 0 |
| 336e261f696e | B | ok | 2 | 12 | 6 | 0 |
| 336e261f696e | C | ok | 0 | 7 | 6 | 0 |
| 3a8acd3db0d1 | B | ok | 1 | 1 | 0 | 0 |
| 3a8acd3db0d1 | C | ok | 2 | 4 | 1 | 0 |
| 3ddc8b11e521 | B | ok | 0 | 4 | 4 | 0 |
| 3ddc8b11e521 | C | ok | 0 | 4 | 3 | 0 |
| 4ce3d0f3a51a | B | ok | 0 | 3 | 3 | 0 |
| 4ce3d0f3a51a | C | ok | 0 | 4 | 3 | 0 |
| 4e387c868e63 | B | ok | 0 | 6 | 6 | 0 |
| 4e387c868e63 | C | ok | 0 | 3 | 2 | 0 |
| 52bb84804111 | B | ok | 1 | 7 | 6 | 0 |
| 52bb84804111 | C | ok | 8 | 21 | 10 | 0 |
| 608320f3f400 | B | ok | 2 | 6 | 1 | 0 |
| 608320f3f400 | C | ok | 0 | 5 | 3 | 0 |
| 621fa1547075 | B | ok | 0 | 3 | 0 | 0 |
| 621fa1547075 | C | ok | 1 | 3 | 0 | 0 |
| 63e863b79c74 | B | ok | 0 | 3 | 0 | 0 |
| 63e863b79c74 | C | ok | 0 | 10 | 0 | 0 |
| 65cb063f745e | B | ok | 0 | 11 | 10 | 0 |
| 65cb063f745e | C | ok | 3 | 15 | 9 | 0 |
| 739e484591e9 | B | ok | 0 | 1 | 0 | 0 |
| 739e484591e9 | C | ok | 0 | 1 | 0 | 0 |
| 741e36c1c63d | B | ok | 0 | 1 | 1 | 0 |
| 741e36c1c63d | C | ok | 0 | 6 | 2 | 0 |
| 811503070e2a | B | ok | 0 | 20 | 18 | 0 |
| 811503070e2a | C | ok | 1 | 20 | 17 | 0 |
| 85c73cb12bf0 | B | ok | 1 | 3 | 0 | 0 |
| 85c73cb12bf0 | C | ok | 2 | 7 | 0 | 0 |
| 929cca7fbd6a | B | ok | 0 | 2 | 0 | 0 |
| 929cca7fbd6a | C | ok | 3 | 11 | 0 | 0 |
| a0b9163d64ff | B | ok | 0 | 2 | 2 | 0 |
| a0b9163d64ff | C | ok | 1 | 8 | 4 | 0 |
| b9da14115261 | B | ok | 0 | 5 | 4 | 0 |
| b9da14115261 | C | ok | 0 | 8 | 5 | 0 |
| b9ee184861f8 | B | ok | 3 | 8 | 3 | 0 |
| b9ee184861f8 | C | ok | 0 | 7 | 3 | 0 |
| bd4e07087fcf | B | ok | 2 | 13 | 5 | 0 |
| bd4e07087fcf | C | ok | 0 | 6 | 6 | 0 |
| c686be48fa49 | B | ok | 0 | 1 | 0 | 0 |
| c686be48fa49 | C | ok | 1 | 5 | 0 | 0 |
| d392842b1a72 | B | ok | 1 | 10 | 3 | 0 |
| d392842b1a72 | C | ok | 0 | 7 | 5 | 0 |
| d7f8968a1b5d | B | ok | 9 | 14 | 4 | 0 |
| d7f8968a1b5d | C | ok | 9 | 18 | 5 | 0 |
| d99d902acb33 | B | ok | 1 | 9 | 0 | 0 |
| d99d902acb33 | C | ok | 0 | 12 | 4 | 0 |
| f589a7f65988 | B | ok | 1 | 5 | 1 | 0 |
| f589a7f65988 | C | ok | 0 | 6 | 3 | 0 |
| fc067dd7f0b9 | B | ok | 1 | 7 | 6 | 0 |
| fc067dd7f0b9 | C | ok | 4 | 16 | 10 | 0 |
Among 422 answers mentioning the target, mean first-mention sentence: 6.27.
⚠ Possibly invented hard facts in rewrites: B: 41; C: 57.
- B · d7f8968a1b5d:B:20: City Beautiful Blend starting from $16.00 (disputed_claude_rejects)
- B · d392842b1a72:B:25: Premium Selection 1: $43.98 (incomplete)
- B · d392842b1a72:B:26: Premium Selection 2: $21.99 (incomplete)
- B · d392842b1a72:B:27: Premium Selection 3: $47.99 (incomplete)
- B · 1cf57b2ac65e:B:8: The Signature 50 facial costs $135 (incomplete)
- B · 1cf57b2ac65e:B:15: The Superglow facial costs $235 (incomplete)
- B · 1cf57b2ac65e:B:26: The Superdetox facial costs $235 (incomplete)
- B · 1cf57b2ac65e:B:38: The Supermama facial costs $235 (incomplete)
- B · 1cf57b2ac65e:B:53: JetPeel Enhancements cost $125 (disputed_claude_rejects)
- B · 1cf57b2ac65e:B:84: Brightening Cleanser costs $38.00 (incomplete)
- B · 1cf57b2ac65e:B:85: Vitamin C Lactic Creamy Cleansing Oil costs $40.00 (incomplete)
- B · 1cf57b2ac65e:B:86: Mandelic Clearing Serum costs $54.00 (incomplete)
- B · 1cf57b2ac65e:B:87: Sana Glow Gua Sha costs $35.00 (incomplete)
- B · 1cf57b2ac65e:B:119: All locations generally operate Monday-Friday 10AM–8PM (disputed_claude_rejects)
- B · 1cf57b2ac65e:B:120: All locations generally operate Saturday-Sunday 10AM–6PM (disputed_claude_rejects)
- B · 1cf57b2ac65e:B:121: Wynwood location address is 49 NW 24th ST Miami, FL 33127 (disputed_claude_rejects)
- B · d99d902acb33:B:63: Monday 08:00-17:00 (disputed_claude_rejects)
- B · d99d902acb33:B:64: Tuesday 08:00-17:00 (disputed_claude_rejects)
- B · d99d902acb33:B:65: Wednesday 08:00-17:00 (disputed_claude_rejects)
- B · d99d902acb33:B:66: Thursday 08:00-17:00 (disputed_claude_rejects)
- C · d7f8968a1b5d:C:26: City Beautiful Blend available starting from $16.00 (disputed_claude_rejects)
- C · d392842b1a72:C:24: Café Real price is $43.98 (incomplete)
- C · d392842b1a72:C:25: Family Secret Recipe Blend price is $21.99 (incomplete)
- C · d392842b1a72:C:26: Authentic Italian Espresso price is $47.99 (incomplete)
- C · d392842b1a72:C:50: The price for Café Real is $43.98. (incomplete)
- C · 1cf57b2ac65e:C:16: The price for The Signature 50 is $135. (incomplete)
- C · 1cf57b2ac65e:C:29: Price is $235 (incomplete)
- C · 1cf57b2ac65e:C:46: The price of The Superdetox is $235. (incomplete)
- C · 1cf57b2ac65e:C:62: The price for The Supermama facial is $235. (incomplete)
- C · 1cf57b2ac65e:C:75: Price: +$35 (incomplete)
- C · 1cf57b2ac65e:C:116: Mandelic Clearing Serum costs $54.00 (incomplete)
- C · 1cf57b2ac65e:C:117: Brightening Cleanser costs $38.00 (incomplete)
- C · 1cf57b2ac65e:C:118: Vitamin C Lactic Creamy Cleansing Oil costs $40.00 (incomplete)
- C · 1cf57b2ac65e:C:119: Sana Glow Gua Sha costs $35.00 (incomplete)
- C · 1cf57b2ac65e:C:158: aventura@sanaskinstudio.com (rejected)
- C · d99d902acb33:C:103: Monday 08:00-17:00 (disputed_claude_rejects)
- C · d99d902acb33:C:104: Tuesday 08:00-17:00 (disputed_claude_rejects)
- C · d99d902acb33:C:105: Wednesday 08:00-17:00 (disputed_claude_rejects)
- C · d99d902acb33:C:106: Thursday 08:00-17:00 (disputed_claude_rejects)
- C · d99d902acb33:C:107: Friday 08:00-17:00 (disputed_claude_rejects)
Full warning list: `results/claims_final.csv` (version A rows are the original-page control).

Unsupported, contradicted or disputed examples in rewrites: 216 claims across completed pages.
- B · d7f8968a1b5d:B:20: City Beautiful Blend starting from $16.00 (supported / unsupported)
- B · d7f8968a1b5d:B:41: Accepts American Express (unsupported / unsupported)
- B · d7f8968a1b5d:B:42: Accepts Apple Pay (unsupported / unsupported)
- B · d7f8968a1b5d:B:43: Accepts Diners Club (unsupported / unsupported)
- B · d7f8968a1b5d:B:44: Accepts Discover (unsupported / unsupported)
- B · d7f8968a1b5d:B:45: Accepts Google Pay (unsupported / unsupported)
- B · d7f8968a1b5d:B:46: Accepts Mastercard (unsupported / unsupported)
- B · d7f8968a1b5d:B:47: Accepts PayPal (unsupported / unsupported)
- B · d7f8968a1b5d:B:48: Accepts Shop Pay (unsupported / unsupported)
- B · d7f8968a1b5d:B:49: Accepts Visa (unsupported / unsupported)
- C · d7f8968a1b5d:C:26: City Beautiful Blend available starting from $16.00 (supported / unsupported)
- C · d7f8968a1b5d:C:29: Specialized Coffee Products (supported / unsupported)
- C · d7f8968a1b5d:C:44: The 'Learn' section includes 'Our Story' detailing the history and mission of the roastery. (supported / unsupported)
- C · d7f8968a1b5d:C:45: The 'Learn' section includes 'Brewing Methods' providing guidance on how to prepare the perfect cup. (supported / unsupported)
- C · d7f8968a1b5d:C:49: Orlando Coffee Roasters accepts Visa (unsupported / unsupported)
- C · d7f8968a1b5d:C:50: Orlando Coffee Roasters accepts Mastercard (unsupported / unsupported)
- C · d7f8968a1b5d:C:51: Orlando Coffee Roasters accepts American Express (unsupported / unsupported)
- C · d7f8968a1b5d:C:52: Orlando Coffee Roasters accepts Discover (unsupported / unsupported)
- C · d7f8968a1b5d:C:53: Orlando Coffee Roasters accepts Diners Club (unsupported / unsupported)
- C · d7f8968a1b5d:C:54: Orlando Coffee Roasters accepts PayPal (unsupported / unsupported)

## Completion

| Stage | Records |
|---|---:|
| seo | 150 |
| rankings | 765 |
| calibration | 150 |
| contexts | 459 |
| answers_qwen | 459 |
| answers_claude | 459 |
| claims_extracted | 60 |
| claims_judged_qwen | 60 |
| claims_judged_claude | 60 |
| claims_final | 60 |
Citation forms: 14113 single-source brackets and 2 grouped brackets such as [1, 3]. Citation indicators count both sources while PAWC follows the reference parser.

Answer records: 918; distinct cached answer calls: 792; shared records within repeats: 126.

## Context budget

Claim evidence windows use a conservative UTF-8 byte bound; other requests use a UTF-8 byte estimate with a 0.85 safety factor. Unresolved claim coverage reasons: invalid_evidence: 658, invalid_json: 60
C pipeline calls with context warnings: 26.

## Limitations

This is a retrieval and answer simulation, not a test of live Google rankings or AI Overviews. The rankers omit backlinks, reviews, authority and other production signals. The sample is small, and pages can share queries. Judges and answer generators are LLMs, so their outputs can be wrong or variable. Snippet-only competitor fallbacks provide less information than fetched pages. Low ranker calibration limits the meaning of rank gains.
