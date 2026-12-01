# Capítulos 11 e 12: Deployment and serving | Running on your laptop

Deploy do `Qwen2.5-0.5B-Instruct` em três cenários, do servidor ao celular:

| Demo | Cenário | Stack | Pasta |
|------|---------|-------|-------|
| 1 | Nuvem / produção | ONNX Runtime + FastAPI + Docker | [`demo1_cloud_onnx/`](demo1_cloud_onnx/) |
| 2 | Laptop local | GGUF `Q8_0` (`llama.cpp`) + Ollama + Open WebUI | [`demo2_local_gguf/`](demo2_local_gguf/) |
| 3 | Android | MLC LLM / Apache TVM (`q4f16_1` + OpenCL) + APK | [`demo3_android_mlc/`](demo3_android_mlc/) |

- **Notebook da apresentação:** [`apresentacao_slms_deploy.ipynb`](apresentacao_slms_deploy.ipynb)
- **Guia técnico (formatos de precisão, quantização e arquitetura das demos):** [`guia.md`](guia.md)
- **Diagramas:** [`assets/`](assets/)

## Como executar

Pré-requisitos: [`uv`](https://docs.astral.sh/uv/) e Docker. Para a Demo 3, também o Android SDK/Android Studio e um celular com depuração USB.

```bash
cd caps11e12_deploy
uv sync
uv run jupyter lab apresentacao_slms_deploy.ipynb
```

Execute o notebook a partir desta pasta: os caminhos são relativos a ela. Os pesos dos modelos (`models/`) e os APKs não são versionados; as células do notebook baixam e geram esses arquivos.
