# Fehlerkorrigierende Schreibregel für assoziativen Abruf

```bash
cargo run --locked --release --features tensor --example attention_architecture_search -- --include-delta
```

Der Lauf ergänzt den [assoziativen KV-Vergleich](associative-architecture-search.md)
um dieselben drei Retention-Werte mit der Delta-Schreibregel.
Aus der bisherigen Matrix A entsteht zunächst B = rA. Die
Schreibregel addiert dann das äußere Produkt von Residuum
(v − Bk) und Schlüssel k, geteilt durch 1 + ‖k‖². Bei erneutem
Abruf mit demselben Schlüssel verbleibt dadurch der Anteil
1 / (1 + ‖k‖²) des vorherigen Residuums nach Retention.
Ein orthogonaler Schlüssel erfährt durch die Korrektur keine
Aktualisierung. Der Delta-Readout bleibt in der Value-Skala.
Beim additiven Speicher gilt weiterhin die feste Skalierung
durch die quadrierte Schlüsselnorm.

| Retention | Additiv Val. MSE | Delta Val. MSE | Additiv Test-MSE | Delta Test-MSE | Additiv Testgen. | Delta Testgen. |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0,90 | 1,09797 | 1,09249 | 1,14947 | 1,13814 | 57,2 % | 54,2 % |
| 0,97 | 1,36460 | 1,19691 | 1,39965 | 1,22890 | 65,8 % | 58,4 % |
| 1,00 | 3,87229 | 1,41312 | 3,93733 | 1,43864 | 70,2 % | 61,7 % |

Die [Rohdaten](delta-architecture-search.csv) enthalten alle
18 Kandidaten auf denselben fünf Validierungs- und Test-Seeds.
Delta senkt den MSE bei jedem Retention-Wert, erreicht hier
aber stets geringere Vorzeichengenauigkeit. Mit Retention 0,90
ersetzt es den additiven Speicher auf der Validierungsfront
für die gewählten Ziele. Beide haben 16 persistente Skalare
und berechnen 64 Query-Skalarprodukte pro Sequenz. Die
Delta-Regel berechnet pro Schreibvorgang zusätzlich eine
Vorhersage mit dem Schlüssel und dessen quadrierte Norm.
Dieser Mehraufwand liegt außerhalb der beiden Suchkosten.
Die Vergleichsdaten sind synthetisch und die Modelle untrainiert.
