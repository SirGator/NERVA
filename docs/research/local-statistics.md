# Die Partnerwahl gelingt mit laufenden Summen

Bei 64 möglichen Quellen und zwei Vergleichssignalen benötigt der
Empfänger für ein Fenster von 32 Messungen **2.184 statt 9.480 Bytes**.
Auf 40 neuen Graphen mit je sieben Lernverläufen stimmt die Wahl
der Partner samt Vorzeichen und Zeitpunkten in allen 280 Fällen
mit der gepufferten Fassung überein. Beide erreichen **252 von
280** vollständigen Lösungen. Bei der Wiederholung auf den 80
früheren Graphen stimmen die Pläne und die Zählungen ebenfalls
überein. Die [festgelegten Kriterien](local-statistics-protocol.md)
sind erfüllt.

## Warum das funktioniert

[PredictionWindow](../../src/development/prediction_window.rs)
führt pro Quelle den Mittelwert, die unzentrierte Energie und je
ein zentriertes Produkt mit den lokalen Vergleichssignalen fort.
[LocalResponse](../../src/development/local_response.rs) sammelt
für alle Quellen gemeinsame Statistiken am Empfänger. Ein altes
Quellmittel und die schon aktualisierten Vergleichsmittel liefern
den nächsten Beitrag. Damit lässt sich am Ende des Fensters die
Evidenz für die vorhandene [Partnerregel](../../src/development/local_pairing.rs)
direkt berechnen. Der [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/3fd47b2/docs/local-prediction.md)
gilt für beliebig viele Messungen in reeller Arithmetik.

Die Kosten eines Fensters wachsen bei fester Nachbarschaft mit
der Zahl der Vergleichssignale. Der Messverlauf selbst entfällt.
Die [Wahl der Reizpaare](local-lags.md) benötigt weiterhin die
letzten vier Beobachtungen. Die Lernstatistiken gehören allein
zur Entwicklung des Graphen.

| Messungen | Puffer in Bytes | Laufende Summen in Bytes |
|---:|---:|---:|
| 32 | 9.480 | 2.184 |
| 128 | 37.512 | 2.184 |
| 512 | 149.640 | 2.184 |

Die Tabelle umfasst die Variantenhülle von 136 Bytes und den
benötigten Inhalt, ohne Speicherverwaltung des Allokators.
Ein gepuffertes Beispiel belegt 292 Bytes. Für die laufenden
Summen kommen je Quelle vier FP64-Werte hinzu. Beide Varianten
brauchen zur Übergabe zusätzlich 1.536 Bytes. Einschließlich
dieser Übergabe sinkt der Bedarf von 11.016 auf 3.720 Bytes
bei 32 Messungen. Die Prozesserfassung enthält auch den übrigen
Graphen und ist für diesen lokalen Vergleich zu grob.

## Grenzen der numerischen Gleichheit

| Graphen | Abweichende Pläne | Verschiedene Gewichte | Maximale Abweichung | Geänderte Gitterzählungen |
|---|---:|---:|---:|---:|
| 15991–16070, Wiederholung | 0 / 560 | 7.615 / 8.960 | 1,431 × 10⁻⁶ | 0 |
| 16071–16110, neu | 0 / 280 | 3.838 / 4.480 | 1,193 × 10⁻⁶ | 0 |

Die ältere Fassung rundet jede Vorhersage auf FP32. Bei laufenden
Summen entfällt dieser Zwischenschritt. Sehr knappe Rangfolgen
können daher in anderen Läufen auseinanderlaufen. Für die sieben
Eingabeverteilungen in der [ursprünglichen Reihenfolge](local-recruitment.md)
lösen jeweils 38, 39, 38, 39, 32, 34 und 32 der neuen Graphen
alle 3.072 Prüfungen. Bei 22 Graphen gelingt es in allen sieben
getrennten Verläufen. Nach Sperre der neuen erregenden oder
der neuen hemmenden Kontakte gelingt kein vollständiger Durchgang.

## Reproduktion

~~~sh
cargo test --release --locked --features development --lib local_response
cargo test --release --locked --features development --example local_circuit
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/window.py
OPENBLAS_NUM_THREADS=1 python3 -B docs/research/local-circuit/window.py --run /tmp/new-statistics
~~~

Die [Messungen](local-circuit/statistics) der neuen Graphen
benötigten 102,65 s, die Wiederholung der früheren 89,63 s.
Der maximale RSS betrug je 15.620 KiB. Beide Läufe fanden
parallel mit unterschiedlicher Zahl an Bedingungen statt.

Die [Konsolidierung](local-consolidation.md) prüft, wie stark die
letzten Gewichtsänderungen diese Fehler beeinflussen.
