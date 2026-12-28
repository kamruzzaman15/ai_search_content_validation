# Part 2: GEO rewrite experiment

Selected pages: 30.

## Design

A is the original page; B and C keep A verbatim and add a lead summary, key facts, an FAQ and metadata from one prompt, written by Gemma 4 31B (B) and Claude Opus 5.5 (C). Added sentences with numbers not on the original page are dropped. Claude also answers and judges, so check the per-model splits for self-preference. All versions use one neutral HTML template. Competitors are frozen Part 1 organic and AI Overview pages. No page was published.

## Paired results

Differences are X−Y. Each contrast uses only cells valid for both versions. Coverage divides matched cells by expected cells. Query repeats are averaged before queries; Qwen and Claude receive equal weight.

| Metric | Contrast | Eligible pages | Mean difference | 95% CI | Wilcoxon p | Holm p |
|---|---|---:|---:|---:|---:|---:|
| geo_cited_retrieved | C-A | 30 | 0.075 | -0.028 to 0.192 | 0.247 | 1.000 |
| geo_cited_retrieved | C-B | 30 | 0.086 | -0.011 to 0.200 | 0.587 | 1.000 |
| geo_cited_retrieved | B-A | 30 | -0.011 | -0.147 to 0.119 | 0.808 | 1.000 |
| geo_mentioned_retrieved | C-A | 30 | 0.017 | -0.089 to 0.111 | 0.211 | NA |
| geo_mentioned_retrieved | C-B | 30 | 0.033 | -0.017 to 0.111 | 0.326 | NA |
| geo_mentioned_retrieved | B-A | 30 | -0.017 | -0.144 to 0.094 | 0.444 | NA |
| geo_pawc_retrieved | C-A | 30 | 6.094 | 2.333 to 10.073 | 0.002 | NA |
| geo_pawc_retrieved | C-B | 30 | 3.758 | 0.023 to 8.295 | 0.125 | NA |
| geo_pawc_retrieved | B-A | 30 | 2.324 | -2.778 to 6.824 | 0.024 | NA |
| geo_pawc_share_retrieved | C-A | 24 | 0.038 | 0.020 to 0.056 | 0.000 | NA |
| geo_pawc_share_retrieved | C-B | 24 | 0.015 | 0.001 to 0.027 | 0.025 | NA |
| geo_pawc_share_retrieved | B-A | 22 | 0.022 | 0.010 to 0.035 | 0.002 | NA |
| geo_first_cite_rr_retrieved | C-A | 30 | 0.031 | -0.002 to 0.073 | 0.181 | NA |
| geo_first_cite_rr_retrieved | C-B | 30 | 0.021 | -0.008 to 0.059 | 0.504 | NA |
| geo_first_cite_rr_retrieved | B-A | 30 | 0.010 | -0.020 to 0.044 | 0.643 | NA |
| geo_first_mention_rr_retrieved | C-A | 30 | 0.015 | -0.004 to 0.035 | 0.093 | NA |
| geo_first_mention_rr_retrieved | C-B | 30 | 0.003 | -0.012 to 0.023 | 0.446 | NA |
| geo_first_mention_rr_retrieved | B-A | 30 | 0.012 | -0.013 to 0.036 | 0.061 | NA |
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
| rank_rr_cross | C-A | 30 | -0.047 | -0.133 to 0.021 | 0.376 | 1.000 |
| rank_rr_cross | C-B | 30 | -0.004 | -0.066 to 0.062 | 0.678 | 1.000 |
| rank_rr_cross | B-A | 30 | -0.043 | -0.137 to 0.041 | 0.849 | 1.000 |
| rank_rr_dense | C-A | 30 | 0.002 | -0.072 to 0.068 | 0.373 | NA |
| rank_rr_dense | C-B | 30 | 0.051 | -0.035 to 0.143 | 0.166 | NA |
| rank_rr_dense | B-A | 30 | -0.050 | -0.143 to 0.033 | 0.160 | NA |
| rank_rr_bm25 | C-A | 30 | 0.051 | -0.006 to 0.128 | 0.664 | NA |
| rank_rr_bm25 | C-B | 30 | 0.007 | -0.031 to 0.051 | 0.450 | NA |
| rank_rr_bm25 | B-A | 30 | 0.044 | -0.002 to 0.106 | 0.815 | NA |
| seo_score_content | C-A | 30 | 12.333 | 9.333 to 15.667 | 0.000 | 0.000 |
| seo_score_content | C-B | 30 | -1.000 | -2.333 to 0.000 | 0.083 | 0.666 |
| seo_score_content | B-A | 30 | 13.333 | 10.000 to 17.000 | 0.000 | 0.000 |
| seo_score_all | C-A | 30 | 10.277 | 7.776 to 13.056 | 0.000 | NA |
| seo_score_all | C-B | 30 | -0.834 | -1.946 to 0.000 | 0.083 | NA |
| seo_score_all | B-A | 30 | 11.111 | 8.332 to 14.169 | 0.000 | NA |
| claims_n_rejected | C-A | 0 | NA | NA to NA | 1.000 | NA |
| claims_n_rejected | C-B | 30 | -0.067 | -0.400 to 0.200 | 0.986 | 1.000 |
| claims_n_rejected | B-A | 0 | NA | NA to NA | 1.000 | NA |
| claims_n_uncertain | C-A | 0 | NA | NA to NA | 1.000 | NA |
| claims_n_uncertain | C-B | 30 | 2.533 | 0.567 to 5.000 | 0.092 | NA |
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
| geo_pawc_share_retrieved | C-A | 30 | 24 | 6 | 0 | 0.73 |
| geo_pawc_share_retrieved | C-B | 30 | 24 | 6 | 0 | 0.74 |
| geo_pawc_share_retrieved | B-A | 30 | 22 | 8 | 0 | 0.67 |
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
| B | 3.941 | 0.510 | 0.745 | 0.745 | 0.741 | 0.456 |
| C | 3.843 | 0.471 | 0.824 | 0.824 | 0.816 | 0.492 |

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
| 0dff4ad5890e | B | ok | 0 | 1 | 1 | 0 |
| 0dff4ad5890e | C | ok | 0 | 2 | 1 | 0 |
| 0ff2c5903422 | B | ok | 0 | 8 | 8 | 0 |
| 0ff2c5903422 | C | ok | 0 | 8 | 8 | 0 |
| 146ec7586d59 | B | ok | 0 | 2 | 2 | 0 |
| 146ec7586d59 | C | ok | 0 | 2 | 2 | 0 |
| 1cf57b2ac65e | B | ok | 0 | 11 | 8 | 0 |
| 1cf57b2ac65e | C | ok | 2 | 38 | 21 | 0 |
| 28cdb808e6ca | B | ok | 0 | 3 | 3 | 0 |
| 28cdb808e6ca | C | ok | 0 | 7 | 6 | 0 |
| 336e261f696e | B | ok | 0 | 1 | 0 | 0 |
| 336e261f696e | C | ok | 0 | 0 | 0 | 0 |
| 3a8acd3db0d1 | B | ok | 0 | 2 | 2 | 0 |
| 3a8acd3db0d1 | C | ok | 0 | 2 | 2 | 0 |
| 3ddc8b11e521 | B | ok | 1 | 4 | 0 | 0 |
| 3ddc8b11e521 | C | ok | 0 | 7 | 5 | 0 |
| 4ce3d0f3a51a | B | ok | 0 | 3 | 3 | 0 |
| 4ce3d0f3a51a | C | ok | 0 | 9 | 9 | 0 |
| 4e387c868e63 | B | ok | 0 | 8 | 8 | 0 |
| 4e387c868e63 | C | ok | 0 | 6 | 3 | 0 |
| 52bb84804111 | B | ok | 4 | 12 | 7 | 0 |
| 52bb84804111 | C | ok | 0 | 22 | 18 | 0 |
| 608320f3f400 | B | ok | 0 | 3 | 3 | 0 |
| 608320f3f400 | C | ok | 0 | 2 | 2 | 0 |
| 621fa1547075 | B | ok | 0 | 24 | 24 | 0 |
| 621fa1547075 | C | ok | 0 | 24 | 24 | 0 |
| 63e863b79c74 | B | ok | 0 | 4 | 2 | 0 |
| 63e863b79c74 | C | ok | 0 | 6 | 2 | 0 |
| 65cb063f745e | B | ok | 0 | 5 | 0 | 0 |
| 65cb063f745e | C | ok | 0 | 1 | 0 | 0 |
| 739e484591e9 | B | ok | 0 | 0 | 0 | 0 |
| 739e484591e9 | C | ok | 0 | 0 | 0 | 0 |
| 741e36c1c63d | B | ok | 0 | 1 | 1 | 0 |
| 741e36c1c63d | C | ok | 0 | 1 | 1 | 0 |
| 811503070e2a | B | ok | 1 | 9 | 7 | 0 |
| 811503070e2a | C | ok | 1 | 25 | 18 | 0 |
| 85c73cb12bf0 | B | ok | 0 | 3 | 0 | 0 |
| 85c73cb12bf0 | C | ok | 0 | 0 | 0 | 0 |
| 929cca7fbd6a | B | ok | 0 | 7 | 2 | 0 |
| 929cca7fbd6a | C | ok | 1 | 5 | 0 | 0 |
| a0b9163d64ff | B | ok | 0 | 5 | 4 | 0 |
| a0b9163d64ff | C | ok | 0 | 8 | 6 | 0 |
| b9da14115261 | B | ok | 0 | 8 | 8 | 0 |
| b9da14115261 | C | ok | 0 | 16 | 14 | 0 |
| b9ee184861f8 | B | ok | 0 | 5 | 4 | 0 |
| b9ee184861f8 | C | ok | 0 | 11 | 4 | 0 |
| bd4e07087fcf | B | ok | 0 | 5 | 4 | 0 |
| bd4e07087fcf | C | ok | 0 | 2 | 2 | 0 |
| c686be48fa49 | B | ok | 0 | 2 | 0 | 0 |
| c686be48fa49 | C | ok | 0 | 3 | 1 | 0 |
| d392842b1a72 | B | ok | 0 | 5 | 5 | 0 |
| d392842b1a72 | C | ok | 0 | 5 | 5 | 0 |
| d7f8968a1b5d | B | ok | 11 | 16 | 5 | 0 |
| d7f8968a1b5d | C | ok | 11 | 16 | 5 | 0 |
| d99d902acb33 | B | ok | 0 | 1 | 1 | 0 |
| d99d902acb33 | C | ok | 0 | 1 | 0 | 0 |
| f589a7f65988 | B | ok | 0 | 11 | 11 | 0 |
| f589a7f65988 | C | ok | 0 | 10 | 10 | 0 |
| fc067dd7f0b9 | B | ok | 0 | 12 | 12 | 0 |
| fc067dd7f0b9 | C | ok | 0 | 18 | 18 | 0 |
Among 440 answers mentioning the target, mean first-mention sentence: 6.15.
⚠ Possibly invented hard facts in rewrites: B: 64; C: 82.
- B · unextracted: 0 (1) 1 (deterministic_flag)
- B · 3ddc8b11e521:B:92: Board certification by the American Board of Dermatology (disputed_claude_rejects)
- B · d392842b1a72:B:44: $43.98 (incomplete)
- B · d392842b1a72:B:45: $21.99 (incomplete)
- B · d392842b1a72:B:46: $21.99 (incomplete)
- B · d392842b1a72:B:47: $47.99 (incomplete)
- B · d392842b1a72:B:51: $47.99 (incomplete)
- B · 1cf57b2ac65e:B:39: The price of the Signature 50 service is $135. (incomplete)
- B · 1cf57b2ac65e:B:46: $235 (incomplete)
- B · 1cf57b2ac65e:B:68: $235 (incomplete)
- B · 1cf57b2ac65e:B:87: $235 (incomplete)
- B · 1cf57b2ac65e:B:290: Mandelic Clearing Serum $54.00 (incomplete)
- B · 1cf57b2ac65e:B:291: Brightening Cleanser $38.00 (incomplete)
- B · 1cf57b2ac65e:B:292: Vitamin C Lactic Creamy Cleansing Oil $40.00 (incomplete)
- B · 1cf57b2ac65e:B:293: Sana Glow Gua Sha $35.00 (incomplete)
- B · 811503070e2a:B:43: Sat, Dec 5, 11 AM–2 PM (rejected)
- B · 811503070e2a:B:206: High-Priority Pedicure costs $75 USD (incomplete)
- B · 811503070e2a:B:208: Extensive Callus Therapy Pedicure costs $105 USD (incomplete)
- B · 811503070e2a:B:210: Meridian Man Pedicure costs $75 USD (incomplete)
- B · 811503070e2a:B:214: Meridian Signature Pedicure costs $68 USD (incomplete)
- C · unextracted: 0 (1) 1 (deterministic_flag)
- C · d392842b1a72:C:39: $43.98 (incomplete)
- C · d392842b1a72:C:40: $21.99 (incomplete)
- C · d392842b1a72:C:41: $21.99 (incomplete)
- C · d392842b1a72:C:42: $47.99 (incomplete)
- C · d392842b1a72:C:46: $47.99 (incomplete)
- C · 1cf57b2ac65e:C:17: Signature 50 facial costs $135 (incomplete)
- C · 1cf57b2ac65e:C:19: The Superglow facial costs $235 (incomplete)
- C · 1cf57b2ac65e:C:21: The Superdetox facial costs $235 (incomplete)
- C · 1cf57b2ac65e:C:23: The Supermama facial costs $235 (incomplete)
- C · 1cf57b2ac65e:C:36: Signature 50 costs $135 (incomplete)
- C · 1cf57b2ac65e:C:39: The Superglow costs $235 (incomplete)
- C · 1cf57b2ac65e:C:41: The Superdetox costs $235 (incomplete)
- C · 1cf57b2ac65e:C:43: The Supermama costs $235 (incomplete)
- C · 1cf57b2ac65e:C:72: The price of the Signature 50 service is $135. (incomplete)
- C · 1cf57b2ac65e:C:79: $235 (incomplete)
- C · 1cf57b2ac65e:C:101: $235 (incomplete)
- C · 1cf57b2ac65e:C:120: $235 (incomplete)
- C · 1cf57b2ac65e:C:323: Mandelic Clearing Serum $54.00 (incomplete)
- C · 1cf57b2ac65e:C:324: Brightening Cleanser $38.00 (incomplete)
Full warning list: `results/claims_final.csv` (version A rows are the original-page control).

Unsupported, contradicted or disputed examples in rewrites: 106 claims across completed pages.
- B · d7f8968a1b5d:B:35: 5.0 / 5.0 (1) (unsupported / unsupported)
- B · d7f8968a1b5d:B:41: 5.0 / 5.0 (unsupported / unsupported)
- B · d7f8968a1b5d:B:69: American Express (unsupported / unsupported)
- B · d7f8968a1b5d:B:70: Apple Pay (unsupported / unsupported)
- B · d7f8968a1b5d:B:71: Diners Club (unsupported / unsupported)
- B · d7f8968a1b5d:B:72: Discover (unsupported / unsupported)
- B · d7f8968a1b5d:B:73: Google Pay (unsupported / unsupported)
- B · d7f8968a1b5d:B:74: Mastercard (unsupported / unsupported)
- B · d7f8968a1b5d:B:75: PayPal (unsupported / unsupported)
- B · d7f8968a1b5d:B:76: Shop Pay (unsupported / unsupported)
- B · d7f8968a1b5d:B:77: Visa (unsupported / unsupported)
- C · d7f8968a1b5d:C:38: 5.0 / 5.0 (1) (unsupported / unsupported)
- C · d7f8968a1b5d:C:44: 5.0 / 5.0 (unsupported / unsupported)
- C · d7f8968a1b5d:C:72: American Express (unsupported / unsupported)
- C · d7f8968a1b5d:C:73: Apple Pay (unsupported / unsupported)
- C · d7f8968a1b5d:C:74: Diners Club (unsupported / unsupported)
- C · d7f8968a1b5d:C:75: Discover (unsupported / unsupported)
- C · d7f8968a1b5d:C:76: Google Pay (unsupported / unsupported)
- C · d7f8968a1b5d:C:77: Mastercard (unsupported / unsupported)
- C · d7f8968a1b5d:C:78: PayPal (unsupported / unsupported)

## Completion

| Stage | Records |
|---|---:|
| seo | 90 |
| rankings | 459 |
| calibration | 150 |
| contexts | 459 |
| answers_qwen | 459 |
| answers_claude | 459 |
| claims_extracted | 60 |
| claims_judged_qwen | 60 |
| claims_judged_claude | 60 |
| claims_final | 60 |
Citation forms: 14343 single-source brackets and 1 grouped brackets such as [1, 3]. Citation indicators count both sources while PAWC follows the reference parser.

Answer records: 918; distinct cached answer calls: 822; shared records within repeats: 96.

## Context budget

Claim evidence windows use a conservative UTF-8 byte bound; other requests use a UTF-8 byte estimate with a 0.85 safety factor. Unresolved claim coverage reasons: invalid_evidence: 949, invalid_json: 38
C pipeline calls with context warnings: 0.

## Limitations

This is a retrieval and answer simulation, not a test of live Google rankings or AI Overviews. The rankers omit backlinks, reviews, authority and other production signals. The sample is small, and pages can share queries. Judges and answer generators are LLMs, so their outputs can be wrong or variable. Snippet-only competitor fallbacks provide less information than fetched pages. Low ranker calibration limits the meaning of rank gains.
