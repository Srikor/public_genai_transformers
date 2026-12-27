# Transformer with KV Caching

A simple example of training a decoder-only transformer language model from scratch in PyTorch, with KV caching for text generation. It is trained on the `cosmopedia-v2` subset of the [HuggingFaceTB/smollm-corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) dataset.

## Notes

- **Positional encoding:** uses the traditional sinusoidal positional encoding from the original paper, [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- **KV caching:** each attention layer caches its keys and values during generation, so only new tokens are processed at each step. Training uses the normal full-sequence forward pass.
- **Model:** 8 decoder layers, 4 attention heads, `d_model` of 256.
- **Tokenizer:** GPT-2.
- **Data:** streamed from Hugging Face, so the full dataset is not downloaded up front.

## Usage

```bash
pip install -r requirements.txt
```

Then open [train_transformer_kvcache.ipynb](train_transformer_kvcache.ipynb) and run the cells in order. A GPU is recommended. Sample text is generated periodically during training.

## License

See [LICENSE](LICENSE).
