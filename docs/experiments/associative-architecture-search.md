# Assoziativer Speicher im deklarativen KV-Abrufvergleich

```bash
cargo run --locked --release --features tensor --example attention_architecture_search -- --include-associative
```

Dieser Lauf ergänzt die zwölf [KV-Pläne](attention-architecture-search.md)
um drei Pläne mit `LinearAssociativeMemory` und Retention 0,90,
0,97 oder 1,00. Alle erhalten dieselben Schreib- und Abfragevektoren,
dieselben fünf Seeds und dieselben disjunkten Validierungs- und
Testsequenzen. Die assoziative Ausgabe wird durch 64 geteilt.
Dadurch liefert ein einzelner passender Schreibvorgang ohne
weitere Einträge den ursprünglichen Value. Diese feste
Kalibrierung verwendet keine Daten aus Validierung oder Test.
Alle Kandidaten bleiben untrainiert.

Die beiden Ressourcen auf der Pareto-Front sind persistente
Zustandsskalare und abfrageabhängige Skalarprodukte der Breite 16
pro Sequenz. Der KV-Pfad berechnet eines pro sichtbarem Key,
der assoziative Pfad eines pro Abfrage. Das Kostenmaß erfasst
keine assoziativen Matrix-Updates, KV-Schreibkosten, Sortierung
oder Softmax. Die Rohdaten führen die Anzahl der Planoperationen
pro Schritt separat. Für assoziative Pläne bedeutet `window=0`,
dass sie eine Matrix fester Größe statt eines Zeilenfensters halten.

| Speicher | Zustandsskalare | Query-Skalarprodukte | Val. MSE | Test-MSE | Testgenauigkeit | Pareto |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Assoziativ, 0,90 | 16 | 64 | 1,09797 | 1,14947 | 57,2 % | ja |
| Assoziativ, 0,97 | 16 | 64 | 1,36460 | 1,39965 | 65,8 % | |
| Assoziativ, 1,00 | 16 | 64 | 3,87229 | 3,93733 | 70,2 % | |
| KV-Fenster 8, dicht | 136 | 484 | 1,62093 | 1,50963 | 53,0 % | |
| KV-Fenster 32, dicht | 544 | 1.552 | 0,80018 | 0,76094 | 74,2 % | ja |
| KV-Fenster 64, Budget 0,35 | 1.088 | 2.080 | 0,00156 | 0,00156 | 99,8 % | ja |

Die [Rohdaten](associative-architecture-search.csv) enthalten
alle 15 Kandidaten mit beiden Splits. Retention 0,90 verdrängt
das kurze dichte KV-Fenster von der Validierungsfront. Mit höherer
Retention steigt im assoziativen Pfad die Vorzeichengenauigkeit.
Gleichzeitig wächst bei fester Ausgabeskala der quadratische Fehler.
Der Versuch vergleicht Abruf unter gegebenen Schlüsseln. Er misst
keine Sprachmodellqualität oder Laufzeit.
