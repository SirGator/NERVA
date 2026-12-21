# CPU-Kernprofil für Top-k-Attention

```sh
cargo run --locked --release --features tensor --example attention_profile -- top-k 24
```

Der Benchmark misst 256 Queries mit Breite 24, Fenstergrößen
32, 128 und 512 und Key-Limits 1, 4 und 16. Dense und Top-k
verwenden dieselben deterministischen Eingaben und relativen
Bias-Werte. Die Messreihenfolge wechselt in jedem der sieben
Messpaare nach einem Aufwärmlauf. Der Streaming-Modus misst
256 einzelne Queries an zweigeteilten Fenstern. Der zweite
Modus misst einen gebündelten Vorwärts- und Rückwärtslauf.

Gemessen auf AMD Ryzen 9 7900X mit NERVA `a32ae22`.
Die [CSV](top-k-attention-cpu.csv) enthält die Mediane aller
18 Konfigurationen.

| Modus | Fenster | k | Dicht, ms | Top-k, ms |
| --- | ---: | ---: | ---: | ---: |
| Vorwärts und rückwärts | 512 | 1 | 5,505 | 1,727 |
| Streaming | 512 | 1 | 4,661 | 3,844 |
| Streaming | 32 | 16 | 0,304 | 0,319 |

Top-1 verwendet eine direkte Maximumsuche mit der bestehenden
Gleichstandsregel. Bei einem Gewicht entfällt die exponentielle
Softmax-Normalisierung. Die Scores aller sichtbaren Keys werden
weiterhin berechnet. Das Profil enthält weder Token-Backbone
noch GPU-Kern. Kleine Fenster mit großem ausgewähltem Anteil
können im Streaming durch den Auswahlaufwand langsamer werden.
