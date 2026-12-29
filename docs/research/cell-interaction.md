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

## Der zweite Reiz und der frühere Zustand

Im [Folgeversuch](delayed-interaction-protocol.md) erhält die vorhandene
Update-Regel zusätzlich die vorherige Aktivität. Auch damit erreichte
keiner von 19.440 Fällen die vorab verlangte Lücke nach einer
Verzögerung. Die 2.160 Fälle ohne Rückwirkung reproduzierten alle
bisherigen Messungen.

[Lean](https://github.com/SirGator/NERVA_Math/blob/main/src/NERVA/Dynamics/CellSelectivity.lean)
beweist eine Grenze für die ursprüngliche Aktualisierung. Wenn beide
späteren Aktionen die Reihenfolge der beiden früheren skalaren Zustände
erhalten, fehlt der für diese Aufgabe notwendige Wechsel der Rangfolge.
Das betrifft auch tanh mit nichtnegativem Gedächtnisfaktor und rein
eingangsabhängiger Aktualisierung. Sobald der Anteil vom zurückliegenden
Zustand abhängt, ist diese Voraussetzung gesondert zu prüfen. Das
negative Rasterergebnis schließt andere Lösungen also nicht aus.

### Ein konstruktives Beispiel für zwei gegenläufige Signalpfade

Ein fester Graph aus fünf ReLU-Zellen mit vier gerichteten Synapsen
löst alle 484 Eingaben bei 20 von 30 Kombinationen aus Gedächtnisfaktor
und Verzögerung. Eine Kontrolle mit Gewicht null auf der hemmenden
Kante löst keine der 30 Kombinationen vollständig. Die Netzstruktur und
Gewichte wurden analytisch gewählt. Die Rechnung zeigt die Möglichkeit
im bestehenden Framework. Ein autonomer Erwerb dieser Struktur bleibt
offen. Die Konstruktion ist kein zusätzlicher Teil der Sprachmodelle.

Das erste Neuron liefert den aktuellen Strom x = w A + B für w = mᵈ.
A und B sind bei Abwesenheit null, sonst unabhängig in [0,9, 1,1].
Für w ≤ 2/9 ergibt eine gemeinsame Anregung A = B = 0,9 denselben Wert
wie ein einzelner später Reiz der Stärke 0,9 · (1 + w). Jeder nachfolgende
Mechanismus, dem nur x zur Verfügung steht, erhält identische Eingaben.
Eine zusätzliche Spur kann diese Voraussetzung ändern.

Umgekehrt genügen bei einer unteren Grenze r > 2/9 für w zwei
entgegengesetzte Pfade. Die erregende Relaiszelle liefert x, die
hemmende max(0, x − (1+r)/2) mit doppelter Ausgangsstärke. Die
resultierende ReLU-Antwort ist max(0, min(x, 1+r−x)). Bei genau einem
Reiz beträgt sie mindestens r−0,1. Sonst erreicht sie höchstens
(1+r)/10. Der konstante Vergleichsausgang 11r/20 liegt dazwischen.

Der [Beweis über den gesamten Stärkebereich](https://github.com/SirGator/NERVA_Math/blob/main/src/NERVA/Dynamics/DelayedInteraction.lean)
liefert für die implementierte Wahl r = 0,3 eine Lücke von mindestens
0,07. Die 19 Kombinationen im garantierten Bereich lösten 9.196 von
9.196 Fällen. Die maximale Differenz der tatsächlichen Antwort zur
Formel über alle 29.040 Fälle beider Varianten betrug 2,07 · 10⁻⁷.
Bei m = 0,85 und d = 8 liegt w bei etwa 0,27249. Auch dieser Fall war
vollständig richtig, die erreichte Lücke von 0,04524 aber kleiner.

Die CPU-Messung mit rekurrentem Update benötigte 0,19 s und maximal
21.460 KiB RSS. Für den Graphen waren es 0,06 s und 29.104 KiB.
Die Zeiten schließen die Kompression aus.

[Gate-Messungen](cell-interaction/recurrent.tsv.gz) ·
[Graphmessungen](cell-interaction/paths.tsv) ·
[Graphversuch](../../examples/delayed_interaction.rs)

~~~sh
cargo test --release --locked --example cell_interaction --example delayed_interaction
python3 -B docs/research/cell-interaction/delayed.py
python3 -B docs/research/cell-interaction/run.py /tmp/new-cell-series
python3 -B docs/research/cell-interaction/delayed.py /tmp/new-cell-series
~~~

## Zwei nacheinander anliegende Ströme mit unterschiedlichem Vorzeichen

Der [neue Beweis](https://github.com/SirGator/NERVA_Math/blob/0a234bc/docs/cell-update.md)
liefert eine konkrete Einzelzelle, welche die beiden Diagonalen
zweier Vorgeschichten und zweier Reize trennt. Gegenüber dem
obigen Raster ändern sich sowohl die Parameter als auch die
Reizbedingungen. Beide Zeitpunkte tragen jetzt immer ein Signal,
zuerst positiv, danach negativ. Die frühere Prüfung mit abwesenden
oder vorhandenen positiven Reizen bleibt eigenständig.

Für `memory = 1`, `bias = 0` und `UpdateGate` mit r = 8, a = 8 und
c = 6 ergeben die alten Aktivitäten 0,25 bzw. 0,75 mit den zweiten
Strömen −1,25 bzw. −0,75 die vier Ausgaben 0,12942, −0,31763,
−0,37723 und 0,00185. Die ordnungsgleichen Kombinationen ergeben
positive, die beiden anderen negative Antworten.

Anschließend startet die Zelle jeweils in Ruhe. Der erste Strom
beträgt 0,25 oder 1, der zweite −1,25 oder −0,75. In dieser
explorativen Prüfung schwanken beide unabhängig um bis zu 10 %
in Schritten von 1 %. Das gibt 4 × 21 × 21 Einzelantworten je
Einstellung. Die Trennlücke verwendet die ungünstigsten Werte aus
allen vier Gruppen. Wir haben die Einstellungen aus der Rechnung
abgeleitet und die Reize nach Sichtung der Theorie gewählt.

| m | r | Kleinste gleichgeordnete Antwort | Größte andere Antwort | Trennlücke |
|---:|---:|---:|---:|---:|
|1|8|−0,10343|−0,15687|0,05344|
|1|0,5|0,17170|0,78737|−0,61566|
|1|0|0,17664|0,79167|−0,61503|
|0|8|−0,67334|−0,36091|−0,31243|

Die Schwelle −0,13 trennt sämtliche geprüften Fälle der ersten
Einstellung. Null würde bei der Störung einige verfehlen. Auch
eine Umkehr der Orientierung hilft in den drei Kontrollen nicht.
Das Gitter belegt keine kontinuierliche Intervallschranke. Die
Vorgabe der Parameter zeigt die Darstellbarkeit. Eine Aussage
über die Erreichbarkeit während des Trainings erfordert einen
eigenen Versuch.

~~~sh
cargo test --locked --release --example cell_interaction signed_currents -- --nocapture
~~~

CPU-Lauf einschließlich Teststart rund 1,6 ms, Prozess-RSS bis
12.756 KiB. Der Test verwendet die normalen FP32-Zellübergänge.
