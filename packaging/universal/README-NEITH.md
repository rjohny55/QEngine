# QEngine 2.7.3-neith.4 Universal

Linux x86_64, Python 3.12, CUDA 13-compatible NVIDIA driver. Use a fresh directory. Install the system CUDA 13 libraries required by your model, including cuBLAS and cuBLASLt. Weights are separate. The package is for local checkpoints. The optional Hugging Face Xet transfer client is excluded.

| GPU | Included engines |
|---|---|
| CMP 50HX (SM75) | Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Muse Glimmer 1.5 text |
| CMP 170HX and A100 (SM80) | Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B |
| RTX 3090 (SM86) | All three Qwen engines, Muse Glimmer 1.5, Mistral 5 Nano, Inkling-2-Mini, GPT-OSS-120B, GLM-5.3-Flash, DeepSeek-V4.1-Flash |

Library availability does not guarantee sufficient memory or a panel preset. The launcher checks CUDA-visible devices and model metadata. Use absolute paths. For Python 3.12 installed as python3 set PYTHON=python3.

```sh
CUDA_VISIBLE_DEVICES=0,1 sh launch.sh --model /models/Qwen4 --check-engine
CUDA_VISIBLE_DEVICES=0,1 sh launch.sh --model /models/Qwen4 --host 127.0.0.1 --port 8001
CUDA_VISIBLE_DEVICES=0 sh launch.sh --model /models/Muse-Glimmer-1.5-30B-INT4 --host 127.0.0.1 --port 8001
CUDA_VISIBLE_DEVICES=0,1 MUSE_DRAFT=/models/Muse-Glimmer-1.5-30B-INT4-assistant sh launch.sh --model /models/Muse-Glimmer-1.5-30B-INT4 --host 127.0.0.1 --port 8001
```

Run one example at a time. On SM75 Muse defaults to 8192 context, one slot, KV8, text only and drafts off. It was tested on one or two CMP50 GPUs. Use the same architecture across selected cards. For offline checks use QE_SM=75, 80 or 86 with --check-engine. Explicit QE_ENGINE is checked against the model. The compatibility library for older Qwen4 panels remains in sm75. The Muse SM75 source patch and tests are under muse75/. Apply the patch only in a separate checkout with ARCHS=75.
Set FLASH_DFLASH_MODEL to a compatible local drafter file for DFlash2. The SM75 Qwen4 launcher defaults to tensor parallelism, 262144 context, MTP depth 2 and a 512-token prefill chunk. Adjust limits to available GPU and host memory.

NEITH_QWEN4_VOCAB defaults to auto. With the verified Qwen4 tokenizer and ranking, the server generates a temporary draft ranking with 18519 Cyrillic tokens in the first 65536 rows. It preserves the first 32768 positions and leaves weights and tokenizer files untouched. Unknown files keep the original ranking. Use stock to disable or ru to require a verified Russian profile.

The optional compatibility runtime for older SM75 weights is under legacy-qwen4. The new ranking applies to the main Qwen4 server only.

### neith.3
On two SM75 devices Muse uses `GLIMMER_TOGETHER=1,gain=4` by default. An explicit environment value takes precedence. Other models and single-card defaults are unchanged. The SM75 attention patch synchronizes warp lanes before the tile-ready signal. The bundled measurements.json describes earlier baseline tests.

### neith.4
Dual SM75 Muse Glimmer uses the W4A8 prefill kernel, four-warp decode, draft weight prefetch and DFlash2 budget calibration with a Russian whole-word prior. The assistant still requires MUSE_DRAFT or --assistant. Environment overrides take precedence. Set NEITH_FREQ=0 to disable the word prior. No HTTP API or Qwen library changes. Reproduction instructions and attribution are in muse75/neith4 in the archive and packaging/universal/neith4 in the source.
