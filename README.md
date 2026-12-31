# Fin-Debate: A Multi-Agent LLM Framework for Automated Fact-Checking in the Financial Domain

This repository contains the code and datasets for our paper on evidence-grounded financial fact-checking with adversarial multi-agent deliberation.

## Repository Structure

```
.
├── politifact_scraping.py          # PolitiFact data scraping script
├── evidence_collection.py          # Evidence Preparation Module
├── fact_check_verdicts.py          # Decision-Making Module
├── compute_metrics.py              # Evaluation metrics
├── datasets/
│   ├── FinPoli_2168.csv
│   ├── FinFact_240.csv
│   └── Corporate_Claims_535.csv
├── requirements.txt
└── CITATION.cff
```

## Datasets

| Dataset | Claims | TRUE | HALF-TRUE | FALSE | Claims evaluated in the paper |
|---|---|---|---|---|---|
| FinPoli | 2,168 | 853 | 190 | 1,125 | 2,137 |
| FinFact-240 | 240 | 80 | 80 | 80 | 240 |
| Corporate news | 535 | 124 | – | 411 | 501 |

- **FinPoli** contains financial claims collected from PolitiFact (2007–2025). The five PolitiFact labels are merged into three: mostly-true into TRUE and mostly-false into FALSE. Each claim has a link to its PolitiFact article.
- **FinFact-240** is a balanced subset of the public [Fin-Fact](https://github.com/IIT-DM/Fin-Fact) dataset.
- **Corporate news** contains claims about companies with TRUE and FALSE labels and a source link.

## Evidence Collection

- Knowledge base pages for FinPoli and FinFact-240 were found with Google. Those for corporate news were found with AI-based web search tools. Additional web queries used Google for all three datasets.
- The search step skips PolitiFact, Snopes, and FactCheck.org, but some evidence used for FinPoli still contained fact-checking content from other pages.
- The collected evidence files are not included in this repository.

## Framework

**Evidence Preparation Module** (`evidence_collection.py`)
- Evidence Extractor: extracts relevant facts and checks their temporal alignment with the claim
- Evidence Verifier: decides whether the evidence is sufficient
- Query Generator: writes targeted queries for missing information
- Conflict Resolver: adds supplementary information when evidence is incomplete

**Decision-Making Module** (`fact_check_verdicts.py`)
- Supportive, Contradictory, and Critical Analysts assess the evidence independently
- Judge reads the three analyses and gives the final verdict

All agents use GPT-4o-mini with temperature 0.

## Usage

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your-key-here"
export SERPAPI_API_KEY="your-key-here"   # evidence collection only
```

Scrape PolitiFact (one search term, first five pages):

```bash
python politifact_scraping.py --query tax --pages 5
```

This is the script used to collect the data. PolitiFact may now block automated requests, in which case it saves an empty file.

Collect evidence. This needs a local knowledge base with page text under `data/kb/claim_{id}/fulltext/`:

```bash
python evidence_collection.py --dataset datasets/FinPoli_2168.csv --kb-path data/kb/ --output-dir outputs/evidence
```

Generate verdicts from the collected evidence (add `--sample 10` to test on ten claims):

```bash
python fact_check_verdicts.py --evidence outputs/evidence/final_evidence_complete.jsonl --dataset datasets/FinPoli_2168.csv --output-dir outputs/verdicts
```

## Citation

If you use this code or data, please cite:

> Rashid, M., Hong, L., Hossain, T., Wang, N., Hossain, K. S. M. T., Ye, G., & Ryan, S. (2026).
> Fin-Debate: A multi-agent LLM framework for automated fact-checking in the financial domain.
> *Information Processing & Management*. Forthcoming.
