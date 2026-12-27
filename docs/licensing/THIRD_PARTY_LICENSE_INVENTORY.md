# OmniPlay – Third-Party License & Open-Source Readiness Inventory

**Verification Date:** 2026-12-25  
**Repository Commit Baseline:** `52c10e5` (`main`)  
**Project Root `LICENSE` Status:** **PENDING OWNER DECISION** (No root `LICENSE` file exists in the repository; no repository-level license was selected or created automatically during Phase 5.9).

---

## 1. Summary of Verified Compliance Findings

1. **Inference Library vs. Model Weight Distinction:** Python packages wrapping inference runtimes (e.g., `faster-whisper`, `kokoro-onnx`, `sentence-transformers`) frequently carry different licenses from the neural network weights or native C libraries they execute at runtime (`Kokoro-82M` vs `kokoro-onnx` vs `eSpeak NG`; `Ollama` vs `Qwen3`).
2. **Strong Copyleft Dependency Notice (`GPL-3.0+`):** Installed packages **`phonemizer==3.6.0`** and **`phonemizer-fork==3.3.2`** declare **GNU General Public License v3 or later (`GPLv3+`)**, and delegate at runtime to **`eSpeak NG`** (commonly distributed under **`GPL-3.0-or-later`**). **`espeakng-loader==0.2.4`** reports empty/unspecified Python distribution license metadata in `.venv` (`UNKNOWN`) and bundles/loads native eSpeak NG shared libraries. Redistributing OmniPlay bundled with `phonemizer`/`eSpeak NG` triggers copyleft compliance obligations unless replaced or isolated.
3. **Unverified Model Card Notice:** Where model weights were cached outside `.venv` package metadata (e.g. Ollama weights or G2P assets), upstream license identifiers must be double-checked before commercial binary redistribution.

---

## 2. Python Libraries & Runtime Packages (Verified via `.venv` `importlib.metadata`)

| Component | Installed Version | Type | Verified License (`dist.metadata` / Wheel `LICENSE`) | Source / URL | Notes & Review Flags |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `fastapi` | `0.167.0` | Library | `MIT` | https://github.com/fastapi/fastapi | Permissive |
| `uvicorn` | `0.56.0` | Runtime / Server | `BSD-3-Clause` | https://github.com/Kludex/uvicorn/releases | Permissive |
| `sqlalchemy` | `2.1.10` | Library (ORM) | `MIT` | https://www.sqlalchemy.org | Permissive |
| `alembic` | `1.20.1` | Library (Migrations) | `MIT` | https://alembic.sqlalchemy.org | Permissive |
| `pydantic` / `pydantic-settings` | `2.14.4` / `2.16.4` | Library | `MIT` | https://github.com/pydantic/pydantic | Permissive |
| `httpx` / `httpcore` | `0.29.0` / `1.0.9` | Library | `BSD-3-Clause` | https://github.com/encode/httpx | Permissive |
| `certifi` | `2026.11.20` | Library (CA bundle) | `MPL-2.0` | https://github.com/certifi/python-certifi | Weak file-level copyleft (`MPL-2.0`) |
| `python-multipart` | `0.0.34` | Library | `Apache-2.0` | https://github.com/Kludex/python-multipart | Permissive |
| `email-validator` | `2.4.0` | Library | `Unlicense` | https://github.com/JoshData/python-email-validator | Permissive |
| `PyJWT` | `2.15.1` | Library | `MIT` | https://github.com/jpadilla/pyjwt | Permissive |
| `pwdlib` | `0.4.2` | Library | `MIT` (Classifier: `MIT License`; `License` header omitted) | https://frankie567.github.io/pwdlib/ | Permissive |
| `argon2-cffi` | `25.1.0` | Library | `MIT` | https://argon2-cffi.readthedocs.io/ | Permissive |
| `cryptography` | `51.0.1` | Library | `Apache-2.0 OR BSD-3-Clause` | https://cryptography.io/ | Permissive dual license |
| `jsonschema` | `4.26.0` | Library | `MIT` | https://github.com/python-jsonschema/jsonschema | Permissive |
| `pypdf` | `7.3.1` | Library | `BSD-3-Clause` | https://github.com/py-pdf/pypdf/issues | Permissive |
| `numpy` / `soundfile` / `scipy` | `2.5.5` / `0.14.0` / `1.18.1` | Libraries | `BSD-3-Clause` (+ composite permissive notices on `numpy`) | PyPI metadata | Check `libsndfile` LGPL-2.1+ dynamic linking when redistributing binaries |
| `torch` | `2.15.0` | ML Framework | `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause` | https://pytorch.org | Permissive composite |
| `onnxruntime` | `1.32.0` | Inference Runtime | `MIT License` | https://onnxruntime.ai | Permissive |
| `faster-whisper` | `1.2.1` | Inference Library | `MIT` | https://github.com/SYSTRAN/faster-whisper | Permissive (library only; separate from Whisper weights) |
| `ctranslate2` | `4.9.2` | Inference Engine | `MIT` | https://opennmt.net | Permissive |
| `silero-vad` | `6.3` | Library + Bundled VAD Model | `MIT License` | https://github.com/snakers4/silero-vad | Permissive |
| `sentence-transformers` | `6.3.0` | Inference Library | `Apache-2.0` | https://www.sbert.net | Permissive (library only) |
| `transformers` | `5.27.0` | ML Library | `Apache 2.0 License` | https://huggingface.co/transformers | Permissive |
| `kokoro` | `0.9.4` | Inference Library | `Apache-2.0` | PyPI (`kokoro==0.9.4`) | Pulls `misaki` / `phonemizer` / `spacy` |
| `kokoro-onnx` | `0.6.1` | Inference Library | `MIT License` (verified in `kokoro_onnx-0.6.1.dist-info/licenses/LICENSE`, `github.com/thewh1teagle`) | https://github.com/thewh1teagle/kokoro-onnx | Pulls `phonemizer-fork` & `espeakng-loader` |
| `phonemizer` / `phonemizer-fork` | `3.6.0` / `3.3.2` | Runtime G2P Wrapper | **`GPL-3.0-or-later`** (`GNU General Public License v3 or later (GPLv3+)`) | https://bootphon.github.io/phonemizer/ | **Copyleft (`GPLv3+`) review required** |
| `espeakng-loader` | `0.2.4` | Binary G2P Loader | **`UNKNOWN`** in wheel metadata (loads `eSpeak NG`, **`GPL-3.0`** upstream) | PyPI (`espeakng-loader==0.2.4`) | **Copyleft (`GPL-3.0`) & attribution review required** |
| `pytest` / `ruff` / `locust` | `9.2.0` / `0.17.7` / `2.48.0` | Dev/QA Tools (not production runtime) | `MIT` | PyPI metadata | Dev-only tools |

---

## 3. External Runtimes & AI Model Weights

| Component / Model | Identifier / Version | Type | Reported / Known License | Upstream Source Reference | Verification & Redistribution Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ollama** | Local daemon (`127.0.0.1:11434`) | External LLM Runtime Binary | `MIT` (runtime project; not bundled in `.venv`) | https://github.com/ollama/ollama | Installed externally by operator; verify version notice separately if bundled |
| **Qwen3 1.7B** | `qwen3:1.7b` (`8f68893c685c`, `1.4 GB`) | LLM Model Weights | Documented `Apache-2.0` in repo README; exact Ollama Modelfile license **requires upstream model card verification** before binary redistribution | https://huggingface.co/Qwen/Qwen3-1.7B | Do not bundle weights in Git; operators pull via `ollama pull qwen3:1.7b` |
| **Whisper `base.en` / `small`** | Faster Whisper CTranslate2 conversions | STT Model Weights | Original OpenAI Whisper weights are `MIT`; CTranslate2 HF conversions (`Systran/faster-whisper-*`) generally `MIT` | https://huggingface.co/Systran | Verify individual HF repo card if redistributing weights directly |
| **Kokoro-82M ONNX & Voices** | `kokoro-v1.0.onnx` (`325.5 MB`), `voices-v1.0.bin` (`28.2 MB`) | TTS Model Weights | Upstream `hexgrad/Kokoro-82M` weights are `Apache-2.0`; verify `thewh1teagle/kokoro-onnx` release bundle terms | https://huggingface.co/hexgrad/Kokoro-82M / https://github.com/thewh1teagle/kokoro-onnx/releases | Excluded via `.gitignore`; downloaded locally via documented curl commands |
| **BGE Small EN v1.5** | `BAAI/bge-small-en-v1.5` (`384-d`) | Embedding Model Weights | `MIT` (documented on upstream model card) | https://huggingface.co/BAAI/bge-small-en-v1.5 | Downloaded locally to HF cache; `trust_remote_code=False` enforced |
| **eSpeak NG** | Native shared library | System Phonemizer Engine | **`GPL-3.0-or-later`** | https://github.com/espeak-ng/espeak-ng | Required at runtime for phonemization unless replaced by a permissive G2P |

---

## 4. Open Decisions Requiring Owner Action

1. **Select Root License for OmniPlay:** Choose an explicit license for first-party repository code (e.g., `Apache-2.0` vs `MIT` vs `GPL-3.0`) and create a root `LICENSE` file. Note that distributing proprietary SaaS or non-GPL combined binaries while linking `phonemizer`/`eSpeak NG` (`GPL-3.0`) requires careful legal/process isolation or replacing the G2P engine with an Apache-2.0/MIT backend.
2. **Container / Binary Distribution Boundary:** If packaging Docker images or installers in Phase 6, retain separate weight download scripts rather than embedding third-party model weights inside images without corresponding `NOTICE`/`LICENSE` files.
3. **CI Native Dependencies Compatibility:** Ubuntu CI installs system `libsndfile1` (`LGPL-2.1+`) and `espeak-ng` (`GPL-3.0`) dynamically at test time in ephemeral GitHub Actions runners and does not publish release artifacts.
