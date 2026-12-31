# Wie lange erkennt Epre die Reihenfolge?

**Beim ersten isolierten Paar trennen die Vorzeichen bis 25 ms die
Reihenfolgen. Bei 30 und 35 ms sind beide negativ.** Das gilt für die
Messung unmittelbar nach dem zweiten Impuls auf einem Raster von 5 ms.
Für die spätere Gewichtsänderung ist der Zeitpunkt der Lernfreigabe
entscheidend.

## Messung

[Der Versuch](../../examples/centered_lag.rs) verwendet binäre Impulse
wie im [Zweizellversuch](centered-timing.md). Vorlauf (+) bedeutet, dass
die präsynaptische Ankunft vor dem Zielimpuls liegt. Im Nachlauf (−) sind
die beiden Zeitpunkte vertauscht. [DecayingTrace](../../src/learning/traces.rs)
filtert nur die Ankunft mit 10 ms Zeitkonstante. Die Filterausgabe wird bei
1 begrenzt. Beide Mittel in [CenteredDynamics](../../src/learning/centered.rs)
haben 200 ms Zeitkonstante, die Evidenz 20 ms. Mittel und Spuren beginnen
bei null. Die Schrittweite für Gewichte ist 0,04, die Obergrenze 0,95.

Beim ersten Paar aus Ruhe ist im Vorlauf das Vorzeichen der Evidenz das
Vorzeichen der gefilterten Ankunft abzüglich ihres **bisherigen** Mittels.
Die Spur ist bei 30 ms noch 0,049787, aber das Mittel bereits 0,054292.
Die maximale absolute Abweichung zwischen dem Framework mit f32 und der
[geschlossenen Formel](https://github.com/SirGator/NERVA_Math/blob/e4d0000c5f4b84649bd015f209d55b9d75a8f55f/research/validation/CheckCenteredTiming.lean)
mit f64 betrug über beide Reihenfolgen und alle sieben Abstände
$6{,}4\cdot10^{-9}$ oder weniger.

## Wiederholung ohne Zurücksetzen

Pro 160 ms gibt es genau ein Paar. Die Tabelle zeigt die Evidenz am zweiten
Impuls des jeweiligen Paares. Gezählt wird außerdem, wie oft sie im Vorlauf
positiv war. Im Nachlauf war sie durchgehend negativ.

| Abstand | Paar 1 (+) | Paar 1 (−) | Paar 64 (+) | Paar 64 (−) | Positiv (+) |
|---|---:|---:|---:|---:|---:|
| 5 ms | 0,128703 | −0,005461 | 0,111981 | −0,017945 | 64/64 |
| 10 ms | 0,072736 | −0,005327 | 0,056024 | −0,015557 | 64/64 |
| 15 ms | 0,038921 | −0,005195 | 0,022966 | −0,013620 | 64/64 |
| 20 ms | 0,018540 | −0,005067 | 0,003655 | −0,012044 | 64/64 |
| 25 ms | 0,006303 | −0,004942 | −0,007429 | −0,010756 | 1/64 |
| 30 ms | −0,000996 | −0,004820 | −0,013615 | −0,009700 | 0/64 |
| 35 ms | −0,005305 | −0,004701 | −0,016903 | −0,008829 | 0/64 |

Ohne Vorfilter ergeben beide Reihenfolgen in der Kontrollrechnung bei
gleichem Startgewicht 0,48 dieselbe erste und letzte Evidenz sowie dasselbe
Endgewicht. Bei Epre verschiebt die Vorgeschichte den letzten positiven
Messpunkt von 25 auf 20 ms.

## Wann dürfen Gewichte lernen?

Für fünf Startgewichte von 0,28 bis 0,68 in Schritten von 0,10 wurde
$\Delta w=w_+-w_-$ nach 64 Paaren gemittelt. Die zweite Kopie lässt
Gewichtsänderungen nur beim zweiten Impuls zu. Die Spuren laufen auf beiden
Kopien durch und werden in jedem Schritt auf exakte Gleichheit geprüft.
Die zeitliche Freigabe ist ein diagnostischer Eingriff.

| Abstand | Δw durchgehend | Δw nur beim zweiten Impuls | Nur + im groben Abruf | Nur + im feinen Abruf |
|---|---:|---:|---:|---:|
| 25 ms | +0,085742 | +0,004266 | 4/25 | 429/5.000 |
| 30 ms | +0,050599 | −0,004412 | 2/25 | 252/5.000 |
| 35 ms | +0,030165 | −0,009358 | 2/25 | 152/5.000 |

Bei 30 ms **kehrt sich die Gewichtspräferenz um**. Im durchgehenden Lauf
tragen die Schritte mit dem ersten Impuls +0,009242 zur Differenz bei,
jene mit dem zweiten −0,005028 und die Schritte ohne neuen Impuls
+0,046385. Auch in leeren Intervallen wirken die Spuren weiter. Die Summe
aller Einzeländerungen wurde gegen die Endgewichte geprüft.

Für den Abruf wird nur das eingefrorene Gewicht aus dem durchgehenden Lauf
an ein ausgeruhtes NERVA-Neuron mit Schwelle 1 übertragen. Die fünf bzw.
1.000 unterschwelligen Hilfen entsprechen dem Zweizellversuch. Keine
Probe löste ausschließlich nach Nachlauftraining einen Spike aus.
Die Trennungen messen die Breite eines Schwellenbereichs im isolierten
Kontakt. Die Übertragbarkeit auf rückgekoppelte Netze bleibt offen.

```sh
cargo test --locked --offline --release --example centered_lag
cargo run --locked --offline --release --example centered_lag
```
