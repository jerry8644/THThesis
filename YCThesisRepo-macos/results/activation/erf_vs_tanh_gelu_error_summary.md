# Erf GELU vs Tanh-Approx GELU Pure Function Error

本實驗只比較兩個 GELU 定義本身的差異，不包含 fixed-point quantization、LUT interpolation 或 GPT-2 end-to-end drift。

```text
erf GELU  = 0.5 * x * (1 + erf(x / sqrt(2)))
tanh GELU = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))
error     = tanh GELU - erf GELU
```

完整 JSON 結果：`experiments/gelu_erf_vs_tanh_function/erf_vs_tanh_gelu_error.json`

## Summary

| range | x min | x max | points | max abs | mean abs | p99 abs | RMSE | argmax x | signed diff at argmax |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| circuit_range | -64 | 64 | 1000001 | 4.732355e-04 | 1.251958e-05 | 3.972401e-04 | 6.165573e-05 | 2.698880 | 4.732355e-04 |
| gpt2_wikitext2_observed | -36.8805 | 63.0737 | 1000001 | 4.732355e-04 | 1.603240e-05 | 4.256113e-04 | 6.977147e-05 | -2.698956 | 4.732355e-04 |
| zktorch_layer0_cq8192_sf8 | -16 | 16 | 1000001 | 4.732355e-04 | 5.007830e-05 | 4.681616e-04 | 1.233115e-04 | 2.698944 | 4.732355e-04 |

## Interpretation

- 這個數字可作為 ZKTorch-style GPT-2 replacement 的 baseline drift 下限之一，因為 ZKTorch eval 目前把 GPT-2 的 tanh-approx GELU 換成 exact-erf GELU。
- 後續比較 ZKTorch quantization 或 Hermite-LUT approximation 時，應把這裡的 activation-form error 和 fixed-point / LUT error 分開描述。
- 若要和 GPT-2 full WikiText-2 observed range 對齊，可優先引用 `gpt2_wikitext2_observed` 那列。
