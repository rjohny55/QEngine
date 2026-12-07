# NeithOS image and sampled-video input

Start the native server with `--vision 1`. The checkpoint must include `model.visual.*` tensors, the image processor configuration and tokenizer metadata. Vision is off by default for text benchmarks; enabling it changes memory planning. On SM75, use FP16 vision GEMMs (`QE_VISION_DTYPE=fp16`). The Qwen4 encoder streams its weights from host memory and borrows device memory while encoding.

OpenAI chat requests accept `image_url` parts. They also accept `video_url` parts with a URL string or `{ "url": "data:video/mp4;base64,..." }` and an optional integer `max_frames` (default 8, range 1–16). Videos are limited to 32 MiB and 120 seconds. FFmpeg and ffprobe must be installed. Frames are sampled uniformly from the start using the nearest available frame (FFmpeg fps filter) and each image is preceded by its timestamp. The server explains the sampling to the model. This is **sampled-frame understanding**, not a native temporal-video embedding implementation; audio, brief events between sampled frames and continuous motion are not analysed. Invalid videos return HTTP 400. File paths and non-HTTP/non-data URLs are refused.

`/v1/models` advertises image input only when the encoder is loaded; video additionally requires FFmpeg and ffprobe. `/props` exposes `video_mode: sampled_frames` and `audio: false`.

CPU regression: `python3 tests/test_video_input.py`. GPU integration must send actual image/video requests: startup and a non-empty answer alone do not prove recognition. NeithOS stores request bodies, outputs, elapsed times and media fixtures alongside the CMP50 experiment record. No assertion of full-model visual benchmark equivalence follows from these small checks.
