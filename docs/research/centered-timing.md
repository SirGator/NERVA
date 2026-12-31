# Kann eine Synapse die Reihenfolge zweier Impulse speichern?

Bei gleichen Ereigniszahlen unterscheiden die beiden Paarregeln den Vorlauf
vom Nachlauf. Die zentrierte Evidenzspur allein trennt beide Reihenfolgen im
binären Versuch in keinem der 25 Abrufpaare. Eine zusätzliche abklingende
Spur am Eingang ermöglicht bei 5 ms Abstand **20 von 25** Trennungen.
Wandert dieselbe Spur zur Zielzelle, kehrt sich die Präferenz um.

## Versuchsaufbau

[Das Beispiel](../../examples/centered_timing.rs) verwendet zwei echte
NERVA-Neuronen mit einer erregenden, lernfähigen Synapse. Schwelle 1,
Ruhe- und Rücksetzpotenzial 0, Membranzeitkonstante 0,5 ms, Refraktärzeit
2 ms, Leitungsverzögerung 0,2 ms, keine Distanzdämpfung. Eine Obergrenze
von 0,95 hält den isolierten Eingang unter der Schwelle.

Pro Reihenfolge und Startgewicht laufen 64 Wiederholungen à 160 ms ohne
Neustart. Externe Impulse der Stärke 1,1 lösen die Quell- und Zielspikes aus.
Die Zeitdifferenz zählt ab **Ankunft** des Quellimpulses. Bei positivem
Abstand folgt der Zielspike 5 oder 15 ms später. Die Gegenprobe vertauscht
beide Zeitpunkte. Das Programm prüft jede Ankunft und jeden Zielspike gegen
den Zeitplan. Nur gemessene lokale Ereignisse gehen in die Lernregeln ein.

* **A** verwendet [PairStdp](../../src/learning/pair_stdp.rs) mit den
  Standardparametern bis auf die gemeinsame Gewichtsgrenze. **B** ergänzt
  die lokale Ratenkorrektur mit 2 s Zeitkonstante. **C** bleibt eingefroren.
* **D** verwendet das sofortige Produkt beider zentrierten Signale.
  **E** glättet dieses Produkt über 20 ms. Beide Mittelwerte in
  [CenteredDynamics](../../src/learning/centered.rs) haben 200 ms
  Zeitkonstante. Alle 5 ms wird aktualisiert, auch in leeren Intervallen.
  Das Lernsignal ist 1, die Schrittweite 0,04.
* **Epre** und **Epost** ergänzen E um genau eine
  [DecayingTrace](../../src/learning/traces.rs) mit 10 ms Zeitkonstante.
  Sie summiert die abklingenden Eingangssignale bzw. Zielsignale.
  Der an die Zentrierung übergebene Wert ist auf 1 begrenzt. Die Paarregel
  ist in allen zentrierten Varianten abgeschaltet.

## Eingefrorener Abruf

Nach dem Training bekommt jede eingefrorene Kopie denselben Quellimpuls.
An der Zielzelle kommt gleichzeitig mit der synaptischen Übertragung eine
unterschwellige Hilfe an. Für die Startgewichte 0,28 bis 0,68 und die Hilfen
0,25 bis 0,65 in Schritten von 0,10 ergeben sich 25 gepaarte Prüfungen.
Sie vermessen die Schwelle über ein festes Raster. Sie sind keine
unabhängigen Zufallsstichproben. Bei blockiertem Kontakt blieb das Ziel
in jeder Prüfung stumm. Die Gewichte blieben beim Abruf unverändert.

Beim binären Versuch ist $x$ eine beobachtete Ankunft und $u$ ein Zielspike.
Die Tabelle zeigt das mittlere Gewicht und getrennt die Zahl der Abrufpaare,
in denen die Zielzelle ausschließlich nach einer der beiden Trainingsfolgen
feuert. „+“ bedeutet Vorlauf des Eingangs, „−“ Nachlauf.

| Arm | Gewicht +5 ms | Gewicht −5 ms | Nur + / nur − bei 5 ms | Nur + / nur − bei 15 ms |
|---|---:|---:|---:|---:|
| A | 0,899 | 0,019 | 25 / 0 | 22 / 0 |
| B | 0,902 | 0,024 | 25 / 0 | 22 / 0 |
| C | 0,480 | 0,480 | 0 / 0 | 0 / 0 |
| D | 0,443 | 0,443 | 0 / 0 | 0 / 0 |
| E | 0,442 | 0,442 | 0 / 0 | 0 / 0 |
| Epre | 0,829 | 0,394 | 20 / 0 | 11 / 0 |
| Epost | 0,394 | 0,829 | 0 / 20 | 0 / 11 |

Bei ausschließlich prä- oder postsynaptischen Impulsen bleibt der mittlere
Betrag in allen binären Varianten bei 0,480. Bei abwechselnder Reihenfolge
mit 5 ms Abstand erreicht Epre 0,659 und mit vertauschter Startfolge 0,661.
Der starke Vorlaufvorteil erfordert also eine über das Training
wiederkehrende Richtung. Die Richtung der Filterung wurde vorgegeben.
Ob sie sich selbst herausbilden kann, bleibt offen.

## Welches lokale Signal reicht?

Für Epre bei 5 ms Abstand zeigt die Kontrolle mit ausschließlich
präsynaptischen Impulsen, wie stark der Kontakt auf die eigene Wirkung
reagiert.

| Signal | Gewicht + | Gewicht − | Nur Eingang | Abruf nur + | Abruf in beiden |
|---|---:|---:|---:|---:|---:|
| Zielspike | 0,829 | 0,394 | 0,480 | 20 | 5 |
| Spannung nach Reset | 0,851 | 0,851 | 0,851 | 0 | 25 |
| Spannung vor Reset, auf 1 begrenzt | 0,932 | 0,811 | 0,851 | 1 | 24 |
| Sensory-Normierung | 0,500 | 0,500 | 0,500 | 0 | 10 |

Für die Spannung wird eine Kopie der Zelle auf das Abtastende gebracht.
Am Spikezeitpunkt ist die auf 1 begrenzte Spannung vor Reset exakt 1.
Danach fällt sie auf 0. Die Ankunft selbst hebt die Spannung auch ohne
Zielspike an. Daher kann das Gewicht ohne passende Folge stark steigen.

Die zusätzliche Sensory-Kontrolle verwendet $x=|a|/(1+|a|)$ für die
angekommene Amplitude $a$, $u=0{,}5+0{,}5 V$ für die Spannung nach Reset
und Schrittweite 0,01. Bei Epost wird $V$ vor der Verschiebung gefiltert.
Die Zeitkonstanten von Mittel und Evidenz sowie die Abtastdauer sind um
Faktor zehn verkürzt. Diese Kontrolle bündelt mehrere Änderungen. Sie
prüft die Übertragbarkeit auf eine andere Messweise am selben Einzelkontakt.
Sie erlaubt keine Aussage über die Leistung des gesamten Sensory-Netzes.

## Abgleich mit Lean und Wiederholung

Die sechs [bewiesenen Prüffälle](https://github.com/SirGator/NERVA_Math/blob/893a5b8f89624637294b7528332a636bf492ce15/research/validation/CheckCenteredPlasticity.lean)
werden für beide Polaritäten durchgerechnet. Die maximale absolute
Abweichung bei Spur und Endgewicht war im durchgeführten Lauf 0
(Toleranz $10^{-6}$). Dazu gehört der Richtungswechsel bei verspäteter
Modulation. Bei $\alpha=7/8$ wird aus $e_2=-7/16$ im leeren dritten
Schritt $e_3=7/128$. Die Lernregel im Netzversuch hat eine andere Rate.

```sh
cargo test --locked --offline --release --example centered_timing
cargo run --locked --offline --release --example centered_timing
```

Der zweite Befehl schreibt 38 Ergebniszeilen als CSV auf die Standardausgabe.
Die Kontrollwerte für beide alternierenden Startfolgen und die Fälle mit
zwei bzw. keiner Antwort sind enthalten. Die Lean-Abweichung erscheint
getrennt auf der Fehlerausgabe.
