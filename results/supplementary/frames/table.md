## Rotary frame ablation (exploratory)
One basis fit. Qwen3-4B-Base; 16K context; 384 bits; 64 units per domain. [data](supplementary/frames/)
| Method | Both changed |
|---|---:|
| Dense | 73.39 |
| MRA, global frame | 68.60 |
| MRA + A0, global frame | 69.38 |
| MRA, uniform-512 frame | 68.36 |
| MRA + A0, uniform-512 frame | 70.02 |
| MRA, uniform-2048 frame | 68.02 |
| MRA + A0, uniform-2048 frame | 66.02 |
| MRA, multirate frame | 74.41 |
| MRA + A0, multirate frame | 76.37 |
| MRA, shuffled multirate frame | 66.31 |
| MRA + A0, shuffled multirate frame | 68.75 |

