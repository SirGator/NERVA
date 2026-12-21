# Attention-Kürzungsfehler unter festen Key-Budgets

Der Versuch misst, wie stark die renormalisierte Top-k-Auswahl
einen dichten Attention-Readout verändert. Die dichte Referenz
verwendet je Fall dieselben Scores, Values, Masken und Biaswerte
wie die gekürzte Berechnung.

```bash
cargo run --locked --release --features tensor --example attention_profile -- top-k-error 24
```

Die [Rohdaten](top-k-attention-error.csv) enthalten 120 Läufe.
Jede Kombination aus Fensterlänge 32, 128 oder 512, Auswahlbudget
1, 4, 16 oder 32 und Distanzbias 0 oder −0,125 pro Abstand wurde
mit fünf festen Seeds ausgewertet. Je Lauf werden 256 Abfragen
der Breite 24 mit vollständig gefüllten kausalen Fenstern geprüft.
Die Eingaben sind synthetische, deterministisch erzeugte Projektionen
in [−1, 1]. Der Versuch umfasst kein Training und keine Sprachdaten.

## Beobachtungen

Bei Fensterlänge 512 ergeben sich folgende Mittelwerte über die
fünf Seeds. RMSE wird zunächst pro Lauf über alle Abfragen und
Value-Koordinaten bestimmt.

| k | Verworfene Masse ohne Bias | RMSE ohne Bias | Verworfene Masse mit Bias | RMSE mit Bias |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 99,50 % | 0,57621 | 86,04 % | 0,51346 |
| 4 | 98,20 % | 0,28811 | 58,11 % | 0,19180 |
| 16 | 93,78 % | 0,13951 | 13,03 % | 0,02914 |
| 32 | 88,61 % | 0,09486 | 1,77 % | 0,00370 |

Bei Top-16 stieg die mittlere verworfene Masse ohne Bias von 37,31 %
bei Fenster 32 über 79,50 % bei Fenster 128 auf 93,78 % bei Fenster
512. Mit Distanzbias lagen die Werte bei 11,40 %, 13,03 % und
13,03 %. Der Bias verändert die dichte Referenz und konzentriert
ihre Masse in diesem Aufbau auf jüngere Keys.

Die Mittelwerte verdecken einzelne größere Abweichungen. Bei Top-1
und Fenster 512 stieg der größte beobachtete absolute Koordinatenfehler
mit Bias von 1,06931 auf 1,32315, obwohl der mittlere RMSE sank.
Die aus der Value-Spannweite und der verworfenen Masse berechnete
Schranke hielt in allen 737.280 geprüften Koordinaten bis auf die
einkalkulierte Gleitkommatoleranz. Der Versuch misst den lokalen
Readout-Fehler. Schlüsse auf Sprachmodellqualität benötigen
separate Experimente mit trainierten Modellen.
