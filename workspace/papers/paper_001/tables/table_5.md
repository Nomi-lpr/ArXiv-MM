```markdown
| Method                          | FID↓   | sFID↓  | IS↑    |
|---------------------------------|--------|--------|--------|
| SiT-B/2 + REPA                  | 24.40  | 6.40   | 59.90  |
| + one learnable token           | 23.31  | 6.48   | 63.44  |
| + avg (latent features)         | 24.12  | 6.52   | 60.78  |
| + avg (DINOv2 features)         | 16.86  | 6.67   | 84.91  |
| + DINOv2 class token            | 15.22  | 6.69   | 94.64  |
```