# Solace-Models

Cloud training, pristine-FP16 LoRA merging, and GGUF quantization pipeline for **Solace** — a 100% private, on-device multilingual breakup recovery & emotional support companion built on `Qwen/Qwen3-1.7B` (Apache-2.0).

## Capabilities
- **Full Multilingual Support**: Explicitly trained across all 26 Solace app locales (`en-US/GB/CA/AU`, `zh-Hans/Hant`, `ja`, `ko`, `de`, `fr/fr-CA`, `es-ES/MX`, `pt-BR/PT`, `it`, `nl`, `ru`, `pl`, `sv`, `tr`, `th`, `vi`, `id`, `ar`, `he`) plus 16 global long-tail anchor languages to preserve `Qwen3`'s native 119-language cross-lingual fluency.
- **5 Distinct Personality Camps (`CompanionCamp`)**:
  - `gentle` — Warm-light, steady confidant
  - `cozy` — Tactile, cuddly little companion
  - `serene` — Ultra-minimalist 2-sentence breathing space
  - `grounded` — Dignified, boundary-strong self-reclamation
  - `sharp` — Razor-sharp, witty, fiercely loyal reality check (roasts breadcrumbing/delusion, never insults the user)
- **Safety Redline**: Outputs `<CRISIS>` prefix on genuine self-harm/suicide risk (immediately overriding any camp including `sharp` to gentle grounding, with zero hallucinated phone numbers — native app UI displays verified local hotlines).

## Cloud Pipeline
1. `macos-15` Apple Silicon Metal GPU (`mlx-lm`) trains `r=16, scale=2.0` LoRA adapters across all 28 layers (embeddings & LM head frozen to protect 119-language vocabulary).
2. `ubuntu-latest` merges the FP16/FP32 LoRA weights directly onto pristine FP16 `Qwen/Qwen3-1.7B` (zero double-quantization loss) and exports `IQ4_XS` and `Q4_K_M` GGUFs to GitHub Releases.
