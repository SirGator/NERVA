# Deklarative Suche nach Speicherarchitekturen

```sh
cargo run --locked --release --example memory_architecture_search
```

Das Beispiel erzeugt sechs Pläne als kartesisches Produkt zweier
Stufen. Die erste Stufe ist ausgelassen oder verwendet einen
State-Space-Filter mit Retention 0,25 oder 0,50. Die zweite Stufe
ist ausgelassen oder verwendet einen Filter mit Retention 0,75.
Jeder Filter verwendet den vorhandenen Mechanismus
`MultiScaleMemory`. Der reguläre Plancompiler prüft Typen und
begrenzt die Ausführung auf vier Aufrufe.

Die Aufgabe ist die Rekonstruktion eines deterministischen
Rechtecksignals mit additivem sinusförmigem Rauschen. Jeder Plan
wird auf derselben 256 Werte langen Validierungsfolge ausgewertet.
Die Pareto-Front minimiert Validierungs-MSE, maximale Planaufrufe und
die Zahl der gespeicherten Zustandswerte. Erst nach der Auswahl
werden die Pläne auf den 256 Testwerten ab Position 512 ausgewertet.
Es werden keine Parameter trainiert.

| Architektur auf der Pareto-Front | Planaufrufe | Zustandswerte | Validierungs-MSE | Test-MSE |
| --- | ---: | ---: | ---: | ---: |
| Beide Stufen ausgelassen | 0 | 0 | 0,318492 | 0,320926 |
| Erste Stufe mit Retention 0,25 | 2 | 1 | 0,145385 | 0,144229 |

Die [vollständigen Messwerte](memory-architecture-search.csv) zeigen
auch die dominierten Kandidaten. Beide verketteten Filter erhöhen
hier den Fehler und benötigen mehr Aufrufe und Zustand. Die
Aufrufzahl ist eine strukturelle Obergrenze für den Ausführungsplan.
Sie misst weder Laufzeit noch die Zahl skalarer Operationen.
Die Ergebnisse betreffen dieses Signal und die gewählten
Retentionen. Trainierte Spracharchitekturen bleiben eine eigene
Vergleichsaufgabe.
