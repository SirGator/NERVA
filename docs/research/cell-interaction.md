# Überadditivität und gemischte Selektivität einer einzelnen Zelle

**Die bestehenden Zellfunktionen können kombinierte Reize überadditiv
verarbeiten.** Bei gleichzeitigen Reizen trennten 17 der 378
kontinuierlichen Einstellungen außerdem „genau einer“ von „beide oder
keiner“ mit einem gemeinsamen Sicherheitsabstand über alle getesteten
Stärken. Bei zeitlich getrennten Reizen erreichte keine der 7.560
kontinuierlichen Einstellungen diesen Abstand. Die Zahlen beziehen
sich auf das [vorab gewählte Raster](cell-interaction-protocol.md).
Die Zellen wurden für diese Messung nicht trainiert.

## Vier Antworten derselben Zelle

Bei tanh mit Bias −3 und zwei Reizen der Stärke 1,5 beträgt die
Ruheantwort −0,99505. A oder B allein ergibt jeweils −0,90515. Zusammen
ergeben sie 0. Bezogen auf die Ruheantwort ist der gemeinsame Anstieg
11,07-mal so groß wie der Anstieg durch einen einzelnen Reiz. Ein
großes Verhältnis kann bei einem kleinen Nenner entstehen. Der
absolute Überschuss gegenüber der additiven Erwartung ist hier
0,81524. Der mittlere Wert liegt zwischen der Ruheantwort und der
gemeinsamen Antwort. Eine einzige Schwelle kann die mittlere
Gruppe deshalb nicht von beiden anderen Gruppen trennen.

Bei tanh mit Bias 0 und einem schließenden Update σ(6 − 4 I) ergeben
sich bei Stärke 1 für keinen, genau einen und beide Reize die Werte
0, 0,67081 und 0,11491. Selbst bei unabhängigen Variationen der
Reizstärken bleibt eine Lücke von 0,43756. Diese vorhandene Regel
verwendet den Gesamtstrom I. Zwei Reize und ein einzelner Reiz
gleicher Gesamtstärke führen an dieser Schnittstelle zum exakt
gleichen Ergebnis. Das folgt schon aus der Eingabe der Zellfunktion.
Die Prüfung belegt keine getrennte Verarbeitung von Dendritenästen.

## Alle Messungen

Ü steht für Δ ≥ 0,05 bei zwei über der Ruheantwort liegenden
Einzelantworten. T zählt die Einstellungen mit einer gemeinsamen
Trennlücke von mindestens 0,05 auf allen neun Perturbationen in
einer der beiden möglichen Richtungen.

| Zellfunktion | Ü gleichzeitig / 54 | T gleichzeitig / 54 | Ü verzögert / 1.080 | T verzögert / 1.080 |
|---|---:|---:|---:|---:|
| Identität | 0 | 0 | 0 | 0 |
| tanh | 10 | 0 | 37 | 0 |
| ReLU | 6 | 0 | 6 | 0 |
| SiLU | 24 | 2 | 70 | 0 |
| tanh mit öffnendem Update | 11 | 5 | 0 | 0 |
| tanh mit schließendem Update | 7 | 10 | 78 | 0 |
| tanh mit langsamem Zustand | 9 | 0 | 186 | 0 |

Die beiden SiLU-Fälle und alle fünf Fälle mit öffnendem Update
liegen bei „genau einer“ **unter** den anderen beiden Antworten.
Die zehn Fälle mit schließendem Update liegen **darüber**.
Das zusätzliche langsame Signal erzeugt häufig positive
Wechselwirkungen bei zeitlichem Abstand. Seine Wirkung auf die
Trennlücke ist in diesem Raster unzureichend.

Bei der Spike-Zelle führen zwei simultane Reize von jeweils 0,75
zu einem Spike. Ein einzelner bleibt unterschwellig. Zwei von sechs
gleichzeitigen und vier von 30 verzögerten Konfigurationen haben
Δ ≥ 0,05. Wegen der beiden fehlenden Einzelspikes gilt in keinem
Fall das strengere Kriterium Ü. Keine Spike-Konfiguration erreicht T.
Bei einem Abstand von 1 ms verhindert nach dem ersten Spike die
Refraktärzeit eine zweite Antwort, bei 5 ms ist sie abgelaufen.

## Geltungsbereich

Jede beobachtete Antwort ist ein einzelner Skalar am zweiten
Zeitpunkt. Ein früheres Ereignis kann trotzdem den Verlauf verändern.
Beide Regeln mit Update verwenden in diesem Versuch ausschließlich
den momentanen Eingang zur Steuerung der Aktualisierung. Ein
Rückgriff auf die vorherige Aktivität im Update, mehrere Zellen,
synaptische Spuren und die Entscheidung zwischen zwei aktiven
Ausgängen bleiben durch diesen Versuch offen.

[Einzelmessungen](cell-interaction/results.tsv.gz) ·
[Ressourcen](cell-interaction/resources.tsv) ·
[Versuchscode](../../examples/cell_interaction.rs)

Die 7.974 Zeilen lassen sich ohne externe Daten und GPU erzeugen.
Der CPU-Lauf benötigte rund 0,06 s und bis zu 13.284 KiB Prozessspeicher
einschließlich Prozessstart. Der zweite Durchlauf war bytegleich.

~~~sh
cargo test --release --locked --example cell_interaction
cargo run --release --locked --example cell_interaction > /tmp/neurons.tsv
python3 -B docs/research/cell-interaction/audit.py /tmp/neurons.tsv
python3 -B docs/research/cell-interaction/audit.py
~~~
