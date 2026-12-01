# Upstream Course Wiki Integration Guide

This folder prepares the complete, chapter-ordered **Small Language Model (SLM)** wiki section for a pull request into the upstream course GitHub Pages repository (`victorflll/PPGI058-INTELIGENCIA-ARTIFICIAL-GENERATIVA`).

## Important: Node Fragment, Not a Global Structure File

`integration/small-language-model.json` is a **single `Node` fragment** for `"slug": "small-language-model"`. It is **not** a full replacement for upstream `content/structure.json` (which defines the top-level `course` metadata and all five group sections).

No branch node (`small-language-model`, `chapters`, `profiling`) sets a `"markdown"` field, so the upstream router renders section landing cards as expected.

## Files to Include in the Upstream Pull Request

When opening the PR against `victorflll/PPGI058-INTELIGENCIA-ARTIFICIAL-GENERATIVA`:

1. **Copy the full `content/small-language-model/` directory** into upstream `content/small-language-model/`:
   - `overview.md`
   - `chapters/01-02-slm-domain-specialization.md`
   - `chapters/04-05-inference-and-onnx.md`
   - `chapters/06-09-quantization-and-advanced.md`
   - `chapters/11-12-deployment-and-edge.md`
   - `chapters/13-rag.md`
   - `chapters/pdfs/slm-chapters-1-2.pdf`
   - `chapters/figures/fluxo_geral_slms.svg`, `fluxo_demo1_onnx.svg`, `fluxo_demo2_gguf.svg`, `fluxo_demo3_android_mlc.svg`
   - `practice/profiling/` (all 7 markdown pages, `figures/*.png`, `data/*.json`)
   - `team/team.md`
2. **Update upstream `content/structure.json`:** locate the placeholder section with `"slug": "small-language-model"` inside `sections` and replace that single object with `integration/small-language-model.json`, leaving the other four group sections (`large-language-model`, `llms-in-production`, `agentic-coding`, `generative-deep-learning`) untouched.
3. **Keep notebooks and deployment source trees in `luizpaulobarroca/IAG-2026-SLM`:** do **not** copy `chapters/` into the upstream wiki repo. All wiki pages link directly to the `main` branch of `luizpaulobarroca/IAG-2026-SLM` (commit and push the reorganized `IAG-2026-SLM` `main` branch first so every GitHub blob URL resolves).
4. **Zero build steps and zero renderer changes:** do not modify upstream `index.html`, `assets/js/app.js`, or `assets/css/styles.css`. All pages use plain readable math notation (no KaTeX/MathJax `$` delimiters) and Mermaid 10.9.1 quoted labels.

## Local HTTP Preview Before Opening the PR

Because browsers block `fetch()` over `file://`, preview the PR locally using a copy/fork of `victorflll/PPGI058-INTELIGENCIA-ARTIFICIAL-GENERATIVA`:

1. Copy `content/small-language-model/` into `<upstream-clone>/content/small-language-model/`.
2. Replace the `"slug": "small-language-model"` entry in `<upstream-clone>/content/structure.json` with `integration/small-language-model.json`.
3. Serve `<upstream-clone>` over HTTP:
   ```bash
   python3 -m http.server 8000
   ```
4. Open `http://localhost:8000/#/small-language-model/overview` and verify every chapter page, PDF link, SVG/PNG figure, Mermaid diagram, Prev/Next navigation, and relative `.md` cross-link with zero browser console errors.
