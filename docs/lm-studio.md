# Two things worth trying in LM Studio

Measured with a 9B model (Q4_K_M, 8K context) fully on the GPU of an RTX 4070 laptop, LM Studio 0.4.31:

| Change | RAM used by the model | Speed |
|---|---|---|
| Turn off both "Keep Model in Memory" and "Try mmap()" | 6.2 GB → 1.1–1.5 GB | the same, 43 tokens/s |
| Close the LM Studio window while another app uses the model | not compared | 39–40 → 43 tokens/s |

Not measured: models that do not fit on the GPU, where these memory settings may matter more.
