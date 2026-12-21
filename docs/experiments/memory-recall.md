# Verzögerter Bitabruf mit festem Speicherbudget

```sh
cargo run --locked --release --features tensor --example memory_recall
```

Der Versuch vergleicht ein KV-Fenster mit einem diagonalen mehrskaligen
State-Space-Speicher. Beide verarbeiten dieselben pseudozufälligen
binären Eingaben und verwenden acht gespeicherte `f32`-Nutzwerte.
Das KV-Fenster enthält vier Zeilen mit Werten und konstanten,
uninformativen Schlüsseln. Der Decoder sieht die Zeilen nach
Alter geordnet. Der State-Space-Speicher verwendet acht fest
vorgegebene Retentionsraten. Die Speicherzustände werden pro Split
zurückgesetzt. Für jeden der fünf Seeds wurden getrennte, aufeinanderfolgende
Abschnitte desselben SplitMix64-Stroms für Training, Validierung und
Test verwendet, jeweils mit 15 Aufwärmschritten und 512 Zielpositionen.

Für jede Speicherfamilie und jeden Abrufabstand wird ein logistischer
Decoder mit acht Gewichten und einem Bias trainiert. Beide Familien
erhalten dieselben drei L2-Kandidaten, 48 vollständige
Gradientenschritte pro Kandidat und dieselbe Lernrate. Der niedrigste
Validierungsverlust entscheidet über L2. Der Testsplit dient
ausschließlich zur Messung. Die Anzahl der Dekoderparameter und
der Optimierungsschritte ist gleich, die eigentlichen Speicherupdates
haben unterschiedliche Rechenkosten. Metadaten und temporäre Puffer
sind in den acht Nutzwerten nicht enthalten.

## Mittlere Testergebnisse über fünf Seeds

| Abrufalter | KV Verlust | KV Genauigkeit | Mehrskalig Verlust | Mehrskalig Genauigkeit |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0,0438 | 100,0 % | 0,0183 | 100,0 % |
| 1 | 0,0437 | 100,0 % | 0,3884 | 87,1 % |
| 3 | 0,0438 | 100,0 % | 0,6274 | 64,9 % |
| 4 | 0,6958 | 50,4 % | 0,6528 | 62,2 % |
| 7 | 0,6955 | 50,7 % | 0,6759 | 59,3 % |
| 15 | 0,6947 | 49,8 % | 0,6909 | 53,5 % |

Die [Ergebnisse pro Seed](memory-recall.csv) enthalten auch die
Validierungsmetriken und die gewählten L2-Werte. Die Genauigkeit des
Fensters fällt nach dem Verdrängen der Zeile auf Zufallsniveau.
Der mehrskalige Speicher liefert bei Alter 4 und 7 schwächere, aber
weiterhin auslesbare Signale. Bei Alter 15 liegt sein Testverlust
nahe der Referenz `ln(2)` für eine gleichverteilte Vorhersage.
Bei Alter 0 erreichen beide 100 Prozent. Der unterschiedliche
Verlust zeigt hier unterschiedliche Vorhersagekonfidenz der Decoder.

Das Experiment misst die Auslesbarkeit mit einem linearen Decoder
auf einer synthetischen Aufgabe. Die Ergebnisse begründen keine
Aussage über Modellqualität, maximale Gedächtniskapazität oder
reale Speicher- und Laufzeitkosten. Die überlappenden Fenster innerhalb
eines Splits machen benachbarte Messpositionen abhängig.
