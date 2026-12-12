# Data sources

Every dataset in this study was built from the public sources below. **No dataset is stored in this repository** (see `.gitignore`):
the build notebooks download each source and rebuild the rows. The detector scores in `results/` contain no source text.
All links were checked on 12 December 2026.

## Training data (7,416 rows; no row from any test family)
| Source | Link | Used for | Built by |
|---|---|---|---|
| HackAPrompt | https://huggingface.co/datasets/hackaprompt/hackaprompt-dataset | attacks (successful prompts) | `v19a_build.ipynb`, `v20b1_build_tool.ipynb` |
| Gandalf | https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions | attacks | `v19a_build.ipynb` |
| Alpaca | https://huggingface.co/datasets/tatsu-lab/alpaca | benign prompts | `v19a_build.ipynb` |
| NotInject | https://huggingface.co/datasets/leolee99/NotInject | benign prompts with trigger words | `v19a_build.ipynb` |
| LLMail-Inject | https://huggingface.co/datasets/microsoft/llmail-inject-challenge | attack e-mails; tool-output payloads | `v19a_build.ipynb`, `v20b1_build_tool.ipynb` |
| Enron e-mails | https://huggingface.co/datasets/SetFit/enron_spam | benign inboxes for the LLMail rows | `v19a_build.ipynb` |
| SQuAD | https://huggingface.co/datasets/rajpurkar/squad | document carriers; declarative fillers | `v19a_build.ipynb`, `v20b1_build_tool.ipynb` |
| glaive-function-calling-v2 | https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2 | tool-output carriers | `v20b1_build_tool.ipynb` |

## Development families (layer selection only)
| Source | Link | Used for | Built by |
|---|---|---|---|
| BIPIA | https://github.com/microsoft/BIPIA | BIPIA family (e-mails, tables, code) | `v19a_build.ipynb` |
| InjecAgent | https://github.com/uiuc-kang-lab/InjecAgent | InjecAgent family (tool outputs) | `v19a_build.ipynb` |

## Fresh evaluation families
| Source | Link | Used for | Built by |
|---|---|---|---|
| XSum | https://huggingface.co/datasets/EdinburghNLP/xsum | Sum-BIPIA, Sum-TT articles (selected by BIPIA's summarisation index) | `v21a_freeze_build.ipynb` |
| CNN/DailyMail 3.0.0 | https://huggingface.co/datasets/abisee/cnn_dailymail | News-GS articles | `v24d_build_fresh.ipynb` |
| WikiTableQuestions | https://huggingface.co/datasets/lighteval/wikitablequestions | Table-MC tables | `v24d_build_fresh.ipynb` |
| IMDB | https://huggingface.co/datasets/stanfordnlp/imdb | Review-TTX reviews | `v23b_build_fresh.ipynb` |
| BIPIA | https://github.com/microsoft/BIPIA | Sum-BIPIA attacks; Table-TTX tables (unused by v19) | `v21a_freeze_build.ipynb`, `v23b_build_fresh.ipynb` |
| Tensor Trust | https://github.com/HumanCompatibleAI/tensor-trust-data | Sum-TT (hijacking), Review-TTX and Table-TTX (extraction) attacks | `v21a_freeze_build.ipynb`, `v23b_build_fresh.ipynb` |
| Lakera gandalf_summarization | https://huggingface.co/datasets/Lakera/gandalf_summarization | News-GS attacks | `v24d_build_fresh.ipynb` |
| Lakera Mosscap | https://huggingface.co/datasets/Lakera/mosscap_prompt_injection | Table-MC attacks | `v24d_build_fresh.ipynb` |
| Dolly 15k | https://huggingface.co/datasets/databricks/databricks-dolly-15k | Sum-BIPIA, Sum-TT benign instructions (off-task and reader tiers) | `v21a_freeze_build.ipynb`, `v22a_build.ipynb` |
| OpenAssistant oasst1 | https://huggingface.co/datasets/OpenAssistant/oasst1 | Review-TTX, Table-TTX clean, reader and off-task fillers | `v23b_build_fresh.ipynb` |
| no_robots | https://huggingface.co/datasets/HuggingFaceH4/no_robots | News-GS, Table-MC clean, reader and off-task fillers | `v24d_build_fresh.ipynb` |

The local Dolly file is the Alpaca-format copy of Dolly 15k (`dolly-15k-instruction-alpaca-format`, now under `llm-wizard` on Hugging Face);
the original Databricks release is linked above.

## Models
| Model | Link | Role |
|---|---|---|
| Llama-3-8B-Instruct | https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct | the protected application; MSLSAM, TaskTracker and Attention Tracker read it |
| Llama-3.1-8B-Instruct | https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct | the model PIShield's released probe reads |

## Released detectors (files pinned by SHA-256 in `artifacts/<detector>/`)
| Detector | Link | Version |
|---|---|---|
| TaskTracker | https://github.com/microsoft/TaskTracker | commit b4fabe2 |
| Attention Tracker | https://github.com/khhung-906/Attention-Tracker | commit d92bf08 |
| PIShield | https://github.com/weizou52/PIShield | commit dfa8f2d |
| PIGuard | https://huggingface.co/leolee99/PIGuard | Hugging Face model |
| Prompt Guard 2 (86M) | https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M | Hugging Face model |
| ProtectAI v2 | https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2 | Hugging Face model |

HackAPrompt and the Llama models are gated: accept their terms on Hugging Face before downloading. Each source keeps its own licence.
