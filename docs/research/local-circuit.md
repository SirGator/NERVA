# Wie entstehen erregende und hemmende Pfade?

## Positive Kovarianz verhindert den ersten Kontakt

Wir haben das [vorab festgelegte Reizprotokoll](local-circuit-protocol.md)
zuerst mit der vorhandenen Regel ausgeführt. Bei zwei positiven Eingängen
und einer ReLU-Zelle mit nichtnegativer Schwelle ist ihre Antwort auf
beide Reize mindestens so groß wie die Summe ihrer Einzelantworten.
Bei gleich häufigen Reizfällen und einer Zielantwort nur auf die
Einzelreize folgt aus der
[Rechnung in Lean](https://github.com/SirGator/NERVA_Math/blob/7527f44/src/NERVA/Development/LocalCircuit.lean)

    Kovarianz = (x10 + x01 − x00 − x11) / 8 ≤ 0.

In [zehn Graphen](local-circuit/covariance.tsv) erfüllte **keine von
640 Quellen** die Schwelle 0,000001. Die größte Abweichung von der
Rechnung betrug 2,99 × 10⁻⁸ oder weniger. Alle drei Rangfolgen
lieferten leere Vorschläge. Eine Zufallsauswahl ohne diese Schwelle
schlug in jedem Graph einen Kontakt vor. Ein Kontakt allein belegt
keine Lösung der Aufgabe. Die Schranke benutzt die gleich häufigen
Fälle und die angegebene Antwortform. Andere Zellfunktionen,
bestehende Rückkopplungen oder andere Reizfolgen können das Ergebnis ändern.

## Reproduktion

Vom Repository-Stamm aus, Linux, eine CPU je Prozess. Der erste Lauf
brauchte rund 0,0025 Sekunden bei 12.980 KiB maximalem RSS inklusive
Start und Auswertung, ohne Übersetzung. Die archivierten Tabellen
lassen sich ohne Neuberechnung prüfen.

```sh
python3 -B docs/research/local-circuit/run.py covariance /tmp/nerva-circuit
python3 -B docs/research/local-circuit/run.py
cargo test --release --locked --features development --example local_circuit
```
