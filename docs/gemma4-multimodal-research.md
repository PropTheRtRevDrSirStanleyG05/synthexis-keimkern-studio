# Gemma 4 12B-inspired multimodal input architecture

Gemma 4 12B is an architecture reference only. This project includes no Gemma weights, GGUF files, or external model runtime; its procedural model remains the only model path.

## The reference shape

Google describes Gemma 4 12B as a unified, encoder-free multimodal model. Raw image patches and audio chunks are projected into the same embedding space as text, then consumed by the shared language-model backbone. The 12B design uses 48×48 RGB image patches, adds 2D coordinate information and normalization, and turns raw 16 kHz audio into 40 ms (640-sample) chunks. Video is shown as sampled frames together with the video's audio. These details are specific to the 12B design and should not be generalized to every Gemma 4 size.

## Project implementation

The project's bounded, project-defined input frontends map image patches, audio chunks, and sampled video-frame patches into the tiny recurrent model's 1–8-dimensional input width. These source features remain deterministic and seed-derived; they are not copied Gemma parameters, trained encoders, or pretrained media models. On top of those fixed features, the model can hold three separate bounded square affine matrices—one for images, audio, and video. Each matrix starts as identity, so it preserves the existing seed-derived projection exactly, and its values are clipped to ±4.0. Only paired media training or TTT episodes that contain a modality update its matching matrix; unrelated modality matrices are left unchanged. Text-only training and inference retain the existing behavior.

Paired-media examples train causally on the supplied prompt and target text. Ordinary BPTT updates the relevant modality matrix together with the recurrent and readout parameters. TTT includes only matrices for modalities present in its media input, preserving the causal support/query objective and avoiding unrelated modality updates. Current checkpoints store learned modality matrices. When a matrix is absent, the deterministic frontend uses its identity mapping; a media-training pass can then learn the matrix for the modality present.

- **Images:** the Assistant accepts local PNG, JPEG, or BMP files (up to 5 MiB), decodes them locally, downsizes to a bounded thumbnail, and projects at most sixteen 48×48 RGB patches. The fixed frontend adds seed-derived 2D patch-position terms and normalization before the learned image matrix. This is conditioning, not OCR, object recognition, captioning, or visual reasoning.
- **Audio:** local audio files are decoded through the installed FFmpeg/FFprobe tools to bounded mono 16 kHz PCM, grouped into 640-sample/40 ms chunks and projected by the fixed seed-derived frontend before the learned audio matrix. Audio files are capped at 50 MiB and 30 seconds.
- **Video:** local video is bounded to 50 MiB and 30 seconds, with at most eight sampled 192×192 frames. The fixed image-patch frontend is used for sampled frames, which are tagged as video tokens and pass through the separate learned video matrix. The first embedded audio stream, if present, uses the audio frontend and learned audio matrix; tokens are combined in timestamp order.

The Training Studio provides a GUI-first paired-media editor for image/audio/video plus prompt/target examples, with bounded local decoding and relative-path JSONL manifests confined to the chosen folder. No media decoder or input-frontend bounds were loosened for learned projectors. The paired-media training targets remain character-level; this is not a media-specific recognition objective.

## Important limits

This is not a reproduction of Gemma 4 12B. The embedding width is at most 8, and the project learns only small affine maps on top of deterministic seed features plus its existing tiny recurrent/readout model. There is no evidence that it recognizes images, understands speech, transcribes audio, or reasons semantically about video; any generated output remains an experimental next-symbol continuation, whether the active text checkpoint is character- or token-level. No target-hardware speed, quality, or memory claims follow from this prototype.

## Primary sources

- [Gemma 4 Technical Report, §2.3](https://arxiv.org/html/2607.02770v1) — encoder-free 12B image/audio projection details, 48×48 RGB patches, 2D position information, normalization, and 40 ms audio chunks.
- [Gemma 4 12B Developer Guide](https://developers.googleblog.com/gemma-4-12b-the-developer-guide/) — shared input space, vision and raw-audio projections, and a video example using sampled frames plus audio.
- [Gemma 4 model overview](https://gemma.ai/models/gemma-4/) — identifies 12B as the unified encoder-free multimodal variant and summarizes family modality differences.
- [Google Gemma 4 introduction](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemma-4-12b/) — launch-level architecture description.
