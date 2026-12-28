# Erregende und hemmende Pfade ohne Zielreiz

**Bei ausgeglichener Reizfolge sind in 40 von 40 Graphen funktionale
Pfade entstanden.** Dafür schätzte die Lernregel aus den beiden
Rezeptorsignalen, welcher Anteil der Antwort mit jedem Eingang
linear zusammenhängt. Mit acht zufälligen Zwischenzellen als
Vergleich lösten 32 von 40 Graphen alle Fälle. Der zweite Befund
erreicht die [vorher festgelegte Grenze](local-decorrelation-protocol.md)
genau. Es gibt eine deutliche Abhängigkeit von der Reizverteilung.

## Was selbst entsteht

Der Graph enthält zu Beginn zwei Rezeptoren mit zufälligen positiven
Kontakten zu 64 Zwischenzellen. Diese haben zufällige Schwellen und
feste Polaritäten. Der Empfänger hat anfangs keinerlei Eingänge.
Es gibt keinen Zielreiz und keine externe Aktivierung des Empfängers.
Nur beim Lernen schätzt er seine mittlere Aktivität und deren
Kovarianzen mit einer vorgegebenen Gruppe seiner Nachbarn. Aus dem
letzten vollständigen Fenster schätzt er seine nächste Antwort.
Liegt die Schätzung unter dem konstanten Aktivitätssoll 0,5,
können gerade aktive Quellen erregende Pfade bilden oder hemmende
abschwächen. Bei einem Überschuss kehrt sich die Richtung um.
Die mittlere Aktivität allein ist als Steuergröße unzureichend.

Die [laufenden Statistiken](../../src/development/local_response.rs)
verwenden je Empfänger für k Nachbarn 3k + 1 Fließkommazahlen
und einen Zähler pro Fenster. Zwei Fenster genügen. Die
[Kontaktregel](../../src/development/local_pairing.rs) ist dieselbe
wie im [angeleiteten Versuch](local-circuit.md). Nach der Entwicklung
waren zehn oder elf erregende und fünf oder sechs hemmende
Kontakte aktiv. Der erste hemmende Kontakt entstand im Median
im fünften Durchgang mit Rezeptorvergleich und im vierten mit
Nachbarvergleich. Beim Test wirken nur die gebildeten Synapsen.
Die beiden Arten von Kontakten, Rezeptoren, Nachbarschaft,
Ausgangsstruktur und Aktivitätsziel sind vorgegeben. Die Wahl der
konkreten Eingänge zum Empfänger und ihre Stärke sind gelernt.

## Messungen

Auf zehn Entwicklungsgraphen wurden je Vergleichsgruppe 36 Einstellungen
geprüft. Gewählt wurden κ = 8 und η = 0,1. Mit [Rezeptoren](local-circuit/receptors.tsv)
nach 128 Durchgängen waren 10/10 vollständig, mit [Nachbarn](local-circuit/neighbors.tsv)
nach 32 Durchgängen 8/10. Wegen der unterschiedlichen Übungsdauer
ist die Differenz zwischen diesen zwei Varianten kein isolierter
Effekt der Nachbarschaft. Ein Durchgang enthält 16 Beispiele.

Die [Bestätigung](local-circuit/regulation.tsv) verwendet für beide
Bedingungen dieselben 40 neuen Startwerte. Ein Erfolg erfordert
alle 484 Reizpaare einschließlich der Variationen von ±10 %.
Die Prozentwerte sind das ungewichtete Mittel der vier Fallquoten
Ruhe, A, B und Doppelreiz über die 40 Graphen.

| Eingriff oder Übungsbedingung | Rezeptoren vollständig | Mittel | Nachbarn vollständig | Mittel |
|---|---:|---:|---:|---:|
| Ausgeglichen | 40 | 100,00 % | 32 | 97,72 % |
| Erregende Kontakte blockiert | 0 | 50,00 % | 0 | 50,00 % |
| Hemmende Kontakte blockiert | 0 | 75,00 % | 0 | 75,00 % |
| Beide Pfade wieder offen | 40 | 100,00 % | 32 | 97,72 % |
| Zufällige Quellen, gleiche Wachstumsfolge | 13 | 81,06 % | 2 | 54,61 % |
| Dieselben Zufallsquellen ab Beginn | 9 | 83,74 % | 0 | 51,08 % |
| Nur Mittelwert | 0 | 41,04 % | 0 | 41,19 % |
| Sollaktivität null | 0 | 50,00 % | 0 | 50,00 % |
| Aktivierung je Rezeptor 25 % | 0 | 60,27 % | 12 | 78,57 % |
| Aktivierung je Rezeptor 75 % | 14 | 84,18 % | 2 | 78,94 % |

Bei ausgeschalteter Erregung verfehlten beide Varianten alle
Einzelreize. Ohne Hemmung verfehlten sie alle 17.640 Doppelreize.
Die ursprünglichen Antworten kehrten nach der Freigabe exakt zurück.
Die kleinste gemessene Sicherheitsmarge bei ausgeglichenem Training
mit Rezeptoren betrug 0,0121. Bei den Nachbarn waren nur 38 von 40
Graphen schon bei den nominellen Stärken fehlerfrei. Das Gitter
prüft einzelne Punkte, keine lückenlose Garantie für alle Amplituden.

## Warum das Ergebnis spezifisch ist

Bei genau zwei gleich häufigen unabhängigen binären Eingängen und
Stille bei fehlendem Reiz bestimmen der Mittelwert und beide
Kovarianzen alle übrigen Antworten. Das
[Lean-Modell](https://github.com/SirGator/NERVA_Math/blob/bf6b2cc/src/NERVA/Development/LocalDecorrelation.lean)
beweist diese Identität und eine Schranke für kleine Restkovarianzen.
Bei selteneren Reizen können die drei Forderungen unvereinbar werden.
Der Beweis beschreibt mögliche Antworten, die Lernkonvergenz ist
experimentell geprüft. Mit acht nichtlinearen Nachbarn und in
größeren Aufgaben gelten die Voraussetzungen im Allgemeinen nicht.

Dies ist eine Spezialisierung ohne Zielreiz unter einer bewusst
gewählten Lernregel. Die Entwicklungsparameter wurden mit Kenntnis
der Aufgabe ausgewählt. Die Übertragung auf unregelmäßige
Reizströme, mehrere Ausgänge und Sprachqualität bleibt zu messen.

## Reproduktion

```sh
for probe in receptors neighbors regulation
do
    python3 -B docs/research/local-circuit/run.py "$probe" /tmp/nerva-regulation
done
python3 -B docs/research/local-circuit/regulation.py /tmp/nerva-regulation
cargo test --locked --release --features development --lib development::local_
cargo test --locked --release --features development --example local_circuit
```

Der NumPy-Prüfer verwendet ohne Verzeichnisargument das Archiv.
Er konstruiert alle Zwischenzellen neu aus dem Startwert und
berechnet mit den protokollierten Endkontakten die Ergebnisse
unabhängig nach. Die beiden parallel auf der CPU ausgeführten
Suchläufe dauerten 9,23 s und 9,37 s bei 12.876 und 12.728 KiB
maximalem RSS. Die Bestätigung einschließlich der Kontrollen
dauerte 6,55 s bei 12.780 KiB. Laufzeiten umfassen Graphaufbau und
Gittertest, die Übersetzung ist ausgeschlossen.

[Unregelmäßige Reize und lokale Wechsel](local-change.md)
