# Deklarative Architektursuche für KV-Abruf

```bash
cargo run --locked --release --features tensor --example attention_architecture_search
```

Der Suchraum kombiniert drei Kapazitäten und vier CPU-Readouts.
`ArchitectureSpace` erzeugt zwölf `PlanDocument`-Kandidaten.
Der Plan verbindet eine Query und den Snapshot aus
`WindowMemory` per typisiertem Join und ruft anschließend
`WindowAttention` auf. Die Kompilierung prüft für jeden
Kandidaten Ports, Inferenzeffekte und das Limit von drei
Operationen pro Schritt.

Je Seed und Split gibt es 128 Sequenzen mit 64 Einträgen.
Ein Eintrag besteht aus einem Schlüssel mit 16 Koordinaten
aus {−2, 2} und einem Value aus {−1, 1}. Die letzte Query
enthält den Schlüssel eines früheren Zielwerts. Die Zielposition
durchläuft die 63 möglichen Abstände. Verschiedene Schlüssel
können dieselbe Bitfolge haben. Jedes Beispiel beginnt mit
leerem Cache. Alle Kandidaten erhalten dieselben Eingaben.
Alle fünf Seeds haben getrennt generierte, im Test auf
Duplikate geprüfte Validierungs- und Testsequenzen. In diesem
Abrufversuch werden keine Parameter trainiert.

Die Pareto-Auswahl verwendet Validierungs-MSE, die maximale Zahl
gespeicherter KV-Skalare und die Anzahl der berechneten
Key-Scores über die gesamte Sequenz. Diese beiden Kostenmaße
erfassen weder temporäre Kopien und Sortierung noch Laufzeit.
Der Testsplit wird erst nach Berechnung der Front ausgeführt.

| Fenster | Auswahl | KV-Skalare | Key-Scores | Val. MSE | Test-MSE | Testgenauigkeit | Pareto |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 8 | Dicht | 136 | 484 | 1,62093 | 1,50963 | 53,0 % | ja |
| 8 | Top-1 | 136 | 484 | 1,95625 | 1,79375 | 55,2 % | |
| 8 | Top-4 | 136 | 484 | 1,63508 | 1,51708 | 53,1 % | |
| 8 | Budget 0,35 | 136 | 484 | 1,78604 | 1,65613 | 54,4 % | |
| 32 | Dicht | 544 | 1.552 | 0,80018 | 0,76094 | 74,2 % | ja |
| 32 | Top-1 | 544 | 1.552 | 1,05000 | 1,00625 | 74,8 % | |
| 32 | Top-4 | 544 | 1.552 | 0,84177 | 0,79662 | 75,3 % | |
| 32 | Budget 0,35 | 544 | 1.552 | 0,93752 | 0,86971 | 75,0 % | |
| 64 | Dicht | 1.088 | 2.080 | 0,00202 | 0,00213 | 99,8 % | |
| 64 | Top-1 | 1.088 | 2.080 | 0,00625 | 0,00625 | 99,8 % | |
| 64 | Top-4 | 1.088 | 2.080 | 0,00201 | 0,00212 | 99,8 % | |
| 64 | Budget 0,35 | 1.088 | 2.080 | 0,00156 | 0,00156 | 99,8 % | ja |

Die [Rohdaten](attention-architecture-search.csv) enthalten fünf
Seeds und beide Splits. Bei Kapazität 64 bleibt der Ziel-Key
immer sichtbar. Dort unterscheidet der MSE die Readouts trotz
gleicher Vorzeichengenauigkeit. Für die kurzen Fenster liegt
der Ziel-Key bei vielen Abfragen bereits außerhalb des Caches.
Dichte Attention gewinnt dort nach MSE. Top-1 beziehungsweise
Top-4 erreicht etwas höhere Vorzeichengenauigkeit. Die
Rangfolge hängt damit auch von der gewählten Zielmetrik ab.
