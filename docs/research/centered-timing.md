# Kann eine Synapse die Reihenfolge zweier Impulse speichern?

Bei gleichen Ereigniszahlen unterscheiden die beiden Paarregeln mit
Standardamplituden den Vorlauf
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
  [Standardamplituden](../../src/config/learning.rs) 0,01 für Zunahme und
  0,012 für Abnahme. Beide Zeitkonstanten betragen 20 ms. **B** ergänzt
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

## Erweiterung 1. Messauflösung und kleinere Paaramplituden

Die ersten beiden Zeilen im Hauptvergleich verwenden hundertfach größere
Lernamplituden als das reguläre Sensory-Modell. ASensory und BSensory
ersetzen diese beiden Parameter durch 0,00010 und 0,00012. Die Gewichtsgrenze
bleibt 0,95. Der Zeitplan bleibt gleich. Die folgenden Werte sind
**Änderungen gegenüber dem jeweiligen Startgewicht**, gemittelt über fünf
Startwerte. Eine zusätzliche Abrufreihe prüft je Startwert 1.000 Hilfen
von 0,0005 bis 0,9995 in Schritten von 0,001 auf eingefrorenen Kopien.

| Arm | Änderung +5 ms | Änderung −5 ms | Nur + bei 5 ms von 5.000 | Nur + bei 15 ms von 5.000 |
|---|---:|---:|---:|---:|
| A | +0,418827 | −0,461083 | 4.400 | 3.185 |
| B | +0,421754 | −0,456371 | 4.390 | 3.155 |
| ASensory | +0,004983 | −0,005981 | 55 | 35 |
| BSensory | +0,005044 | −0,005810 | 55 | 30 |

Beim ursprünglichen groben Raster trennen die kleineren Paaramplituden
keines der 25 Abrufpaare. Das feinere Raster zeigt, wie breit der Bereich
trennender Hilfen ist. Bei diesem einzelnen ruhenden Kontakt mit Schwelle
1 entspricht diese Breite bis auf Rasterrundung der Gewichtsdifferenz.
Die Zahlen sind daher eine zusätzliche Funktionskontrolle derselben
Schwellenverschiebung. Sie liefern keine unabhängige Bestätigung.

## Erweiterung 2. Spannung ohne eigenen Beitrag

Kann Epre auch ohne Zielspikes lernen? Die Zielzelle erhält im zweiten
Versuch pro Wiederholung nur 0,5 statt 1,1. Alle Zeitpunkte werden gegen
das Ereignisprotokoll geprüft. Bei 0,5 blieb die Zielzelle im **gesamten
Training** stumm. ASensory, BSensory und Epre mit binärem Spike-Eingang
änderten dann kein Gewicht.

Der neue Messweg `Other` verwendet ausschließlich die lokale Spannung und
die am Kontakt gemessene Ankunft. Aus `NeuronIntegrated` stammen das
Potenzial vor der Integration und die Summe der gleichzeitig integrierten
Eingänge. Ihre Summe ergibt hier das Potenzial $V^*$ vor dem Reset. Ohne
Eingangsereignis liefert eine auf das Abtastende fortgeschriebene Zellkopie
$V^*$. Der Kontakt führt seinen eigenen Beitrag $c$ mit. Für die beobachtete
Ankunftsamplitude $a$ und die Spannung $V$ nach der Integration gilt

$$
c^* = e^{-5/0{,}5}\,c+a,\qquad
u=\operatorname{clip}_{[0,1]}(V^*-c^*),\qquad c'=\min(c^*,V).
$$

Das Minimum löscht den Rest beim Reset auf null. Die Regel beobachtet
weder das Spike-Flag noch die Reizfolge. Diese Zerlegung setzt additive
erregende Eingänge, bekannte passive Abklingzeit, Ruhezustand null, keine
Refraktärüberlappung und höchstens eine Integration pro Intervall voraus.
In diesem Aufbau ist die Restspannung bei unterschwelliger Reizung die
Spannung aus dem anderen Eingang. Ein Eingriff in ein rückgekoppeltes Netz
mit geänderter Spikefolge lässt sich daraus nicht rekonstruieren.

Die Kontrolle `Immediate` zieht nur die aktuelle Ankunft ab. Nach einem
Schritt bleiben rund 0,00454 % des eigenen Beitrags. Bei ausschließlich
präsynaptischen Impulsen steigt das mittlere Gewicht dadurch von 0,480000
auf 0,480008. Mit Restkorrektur bleibt es bei 0,480000.

| Messung | Zielreiz | Änderung +5 ms | Änderung −5 ms | Nur + von 25 bei 5 / 15 ms | Nur + von 5.000 bei 5 / 15 ms |
|---|---:|---:|---:|---:|---:|
| Epre, Other | 1,1 | +0,349351 | −0,085558 | 20 / 11 | 2.176 / 1.131 |
| Epre, Other | 0,5 | +0,233147 | −0,046825 | 14 / 6 | 1.400 / 623 |
| E, Other | 0,5 | −0,019713 | −0,019687 | 0 / 0 | 0 / 0 |
| Epre, Spannung nach Reset | 0,5 | +0,429192 | +0,352589 | 1 / 1 | 383 / 217 |
| Epre, OtherSensory | 1,1 | +0,023940 | −0,004476 | 0 / 0 | 142 / 54 |
| Epre, OtherSensory | 0,5 | +0,012017 | −0,002250 | 0 / 0 | 71 / 27 |

`OtherSensory` setzt die korrigierte Spannung in die Sensory-Normierung
mit Schrittweite 0,01 ein. Der Effekt bleibt klein. Beim starken Reiz wird
die korrigierte Spannung auf 1 begrenzt und entspricht hier dem binären
Zielsignal. Der unterschwellige Versuch zeigt deutlicher, was der zusätzliche
Messweg leistet. Ein eigener Abklingzustand pro Kontakt und eine einseitige
Filterung sind zusätzliche Annahmen. Die Parameter der verschiedenen
Regeln sind nicht auf gleiche Änderungsstärke abgestimmt.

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

Der zweite Befehl schreibt 68 Ergebniszeilen als CSV auf die Standardausgabe.
Enthalten sind beide alternierenden Startfolgen, die groben und feinen
Abrufzahlen sowie pro Reihenfolge die mittlere Nettoänderung und das Mittel
der absoluten Differenzen zwischen Anfangs- und Endgewicht. Die Lean-Abweichung erscheint
getrennt auf der Fehlerausgabe.

Der [Abstandsversuch](centered-lag.md) trennt die erste Reaktion von
den Folgen wiederholter Paare und einer zeitlich begrenzten Lernfreigabe.
