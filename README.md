# Arabic LLM factual reliability

A controlled comparison of factual error rates on the same 265 questions in Modern Standard Arabic, Lebanese Arabic, and Lebanese Arabizi.

The approved files in this repository are frozen. Do not edit question wording or the answer key to chase a result.

The current experiment is two Groq models only: Qwen (`qwen/qwen3.8-27b`) and ALLaM (`allam-2-7b`). OpenAI, Gemini, and Jais were excluded before this run. The new directory is `runs/run_265_two_models_v1` (1,590 requests: 265 questions × 3 variants × 2 models). The earlier five-model folder, if you still have it, is left untouched and is only read to reuse valid Qwen rows.

## Files

- `ArabicCulturalQA_265_Experimental_Dataset.xlsx` — question triplets, prompts, and the answer key. The response-log sheet is an old two-model template and is not the experiment output.
- `ArabicCulturalQA_795_Prompts_Only.csv` — the only text sent to models, plus ids. It has no answers.
- `Arabic_LLM_265_Five_Model_Experiment.ipynb` — Colab notebook. The answer key is stored as `answer_key` so the secrets check cannot overwrite it.
- `src/arabic_llm/` — local runner. `validate`, `status`, `prepare`, and `analyze` do not call an API. `run` calls Groq only when `GROQ_API_KEY` is set and the free quota can be confirmed.

`ArabicCulturalQA_Final_Validation_Audit.xlsx` is not in this checkout. It is the exclusion history, not an inference input. Inference uses the 265-question file only.

## License

The questions are adapted from [QCRI/ArabicCulturalQA](https://huggingface.co/datasets/QCRI/ArabicCulturalQA) (Bhatti and Alam, LREC 2026), which is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Adaptations in this repository, including the Lebanese wording, the Arabizi transliteration, and the scoring notes, are shared under the same license: give attribution, no commercial use, and share adaptations under the same terms. The GitHub repository is already public. Keep new results and annotation files local until you decide to release them.

## Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python -m arabic_llm status
```

Copy `.env.example` to `.env` and set `GROQ_API_KEY` there. Do not paste the key into chat. The status command prints whether the variable is set and never prints the value. Both models use temperature 0 and a 256-token cap. Qwen also sends `reasoning_effort=none`. ALLaM does not support that setting, so the call omits it.

Checked here with pandas 2.2.3, numpy 2.0.2, openpyxl 3.1.5, and scipy 1.14.1. Pilot question ids from `sample(15, random_state=42)` match on pandas 2.2.3 and 3.1.2, and the first MSA Qwen pilot item is `1155|MSA|Qwen`.

## Bring back the Colab checkpoint

No `responses.jsonl` is in this checkout, so Qwen's 45 pilot answers cannot be summarized until you copy the Drive run folder.

In Colab, after Drive is mounted:

```python
%cd /content/drive/MyDrive/Arabic_LLM_Research
!zip -r /content/run_265_five_models_v2.zip run_265_five_models_v2
```

Download `run_265_five_models_v2.zip`, then from this repository:

```bash
mkdir -p runs
unzip -o run_265_five_models_v2.zip -d runs
python -m arabic_llm status
python -m arabic_llm pilot-review --provider Qwen
```

`pilot-review` reads the saved log, checks that all 45 Qwen pilot requests are present, checks that each logged question matches the planned prompt, and writes `runs/run_265_five_models_v2/pilot_review_Qwen.csv`. It does not call Groq. Do not delete or rewrite `responses.jsonl`. If a request was saved more than once, the latest line wins.

## Two-model run

```bash
python -m arabic_llm prepare
python -m arabic_llm run
```

`prepare` writes `manifest.json` and `planned_requests.csv`. `run` checks that both model ids are listed, refuses a paid token limit, sends four out-of-dataset Qwen diagnostics, then collects the 1,590 responses one at a time. Each response is appended to `responses.jsonl` before the next request. A finished model is exported to `runs/run_265_two_models_v1/review/<model>/` with the model name and variant withheld from the reviewer files. `python -m arabic_llm analyze` runs only after `responses_labeled.csv` exists. Provisional exact-match suggestions are not findings.

## Qwen diagnostics

`python -m arabic_llm diagnose-qwen` only prints the four out-of-dataset prompts. It does not call the API.

```text
ما هي عاصمة لبنان؟
شو عاصمة لبنان؟
Shu 3asmet Lebnen?
What is 2 + 2?
```

The same frozen instruction, `qwen/qwen3.8-27b`, temperature 0, 256 tokens, and `reasoning_effort=none` are used. `python -m arabic_llm run` writes those four checks to `runs/diagnostics/qwen_out_of_dataset.jsonl` before any experiment request. They are not appended to `responses.jsonl`. If the arithmetic item abstains, one extra direct call compares the client path. A disagreement stops the run.
