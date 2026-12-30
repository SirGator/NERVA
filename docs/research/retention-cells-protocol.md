# Vorabprotokoll zur Spezialisierung einzelner Zellen

## Frage und Abgrenzung

Beeinträchtigt der Ausfall einer inneren Zelle besonders den Transfer
einer Regel und der einer anderen Zelle besonders das Wiedergeben eines
Fakts, wenn jeweils **dieselben Zielzellen** einen Eingang verlieren?

Die [Hauptstudie](retention-protocol.md) prüft den Erhalt früherer
Treffer und den Zeitbedarf beim Wiederlernen. Sie enthält eine
einseitige Störreihe für auf der Validierung ausgewählte Zellen samt
zufälligen Kontrollen. Im [ersten Block][first] fiel bei den
ausgewählten Zellen eine große Einbuße für Regeln auf. Der
[Einzelfall][path] zeigte außerdem, dass der Abschluss der Antwort
scheitern kann. Das motiviert diesen **zusätzlichen, getrennten
Vergleich**. Die Hauptstudie behält alle ihre Festlegungen und Starts.

Nutze ausschließlich die bereits vorgesehenen Lernzweige, das
[unveränderte CPU-Instrument][instrument] und normale temporäre
Sperren einzelner Synapsen. Keine neue Zellfunktion, kein zusätzlicher
Lernschritt und keine adaptive API. Es werden weder regionale Grenzen
noch Aufgabenrollen im Graphen vorgegeben. Ein Unterschied zwischen
zwei Zellen rechtfertigt noch keinen anatomischen Regionsbegriff.

## Unabhängige Einheiten

Für die Entwicklung sind 18440 bis 18447 reserviert. Die beiden
Richtungsvergleiche verwenden ausschließlich die **16 Startfamilien
18448 bis 18463**. Zum Zeitpunkt der Festlegung läuft der zweite
Dreierblock 18443 bis 18445 der Hauptstudie. Kein für diesen
Zusatzvergleich vorgesehener Bestätigungsgraph ist schon trainiert.
Die Studien verwenden teilweise dieselben Modelle. Sie sind keine
unabhängigen Replikationen voneinander.

Jede einbezogene Startfamilie liefert beide Lernwelten, die zugehörigen
Testfragen und alle ihre Eingriffe. Die vier Kombinationen aus
Fragesymbol und Kategoriepaar sind je viermal besetzt. Die 16 Starts
nutzen das vorhandene Budget. Bei angenommener Streuung der Differenzen
von 20 Prozentpunkten ergibt `2,24 × 20 / √16` ungefähr elf Punkte
halbe Intervallbreite. Kleine Effekte können offenbleiben. Keine
nachträgliche Verlängerung nach beobachteter Richtung.

## Auswahl ohne Testantworten

Verwende je Welt den fertigen A-Graphen und die vorhandene
[Kalibrierung][cal]. Gemessen wird die Abnahme vollständiger
Einzelantworten auf der Validierung, wenn alle ausgehenden Kontakte
genau einer der 32 inneren Zellen gesperrt werden. Für Zelle i sei

~~~text
s(i) = Einbuße neue Regel − Einbuße Fakt
~~~

Die Faktenfragen betreffen geübte Namen in neuen Paaren. Die
Regelfragen betreffen ungeübte Namen. Je Welt wähle unter allen
geordneten Paaren **verschiedener innerer Zellen gleicher Polarität**
das Paar (r,f) mit größtem s(r)−s(f). Bei Gleichstand entscheide
lexikografisch nach aufsteigender r- und dann f-ID. Verlange kein
bestimmtes Vorzeichen des Kalibrierungsergebnisses. Die Auswahl wird
vor dem Test angewandt und für alle späteren Eingriffe derselben Welt
beibehalten. Die Namen r und f beschreiben die Auswahlrichtung.

## Eingriff mit gemeinsamen Zielen

Erzeuge aus dem exportierten Graphen je Quelle die eindeutige Abbildung
von Ziel-ID auf Kontakt-ID. Prüfe feste Endpunkte, Vorzeichen und
eindeutige Kontaktkennungen auch nach B.

1. Ermittle die Schnittmenge der von r und f direkt erreichten Ziele.
2. Sperre auf einer unveränderten Kopie von A die Kante von r zu jedem
   dieser Ziele, auf einer anderen die Kante von f zu jedem dieser
   Ziele. In beiden Fällen verliert jedes gemeinsame Ziel genau einen
   Eingang derselben Polarität. Alle weiteren Kanten bleiben erhalten.
3. Verwende dieselben Sperren auf frischen Kopien nach B. Gemessen
   werden dort auch die neuen und die alten Aufgaben getrennt.
4. Eine leere Schnittmenge ergibt zwei unveränderte Ergebnisse und
   bleibt im Vergleich. Identische Eingaben ohne Sperre und die
   Wiederholung nach Aufheben jeder Sperrserie müssen die gespeicherte
   Referenz reproduzieren. Berichte die Anzahl gemeinsamer Ziele je
   Richtung, entfernte Gewichtssumme, Aktivität der beiden Quellen,
   Zahl nicht geteilter Kontakte und die jeweiligen Änderungen durch B.

Die Kontrolle gleicht Ziele, Kontaktzahl und Polarität an. Die Höhe
der Zustände, die Stärke der Eingänge und die Einbettung beider
Quellen können weiter verschieden sein. Prüfe diese Grenzen sichtbar.

## Zwei vorab gewählte Richtungen

Sei Y(T,x) der Anteil **vollständig richtiger Einzelantworten** bei
Sperre der gemeinsamen Zielkontakte der Quelle x auf A. F umfasst
512 direkte Testantworten auf bekannten Namen, R umfasst 896 direkte
Testantworten auf neuen Namen. Ziffer und Punkt müssen stimmen.
Zähle alle Antworten beider Welten. Eine spätere neue richtige Antwort
kann einen Verlust im Mittel ausgleichen. Berichte die Übergänge
relativ zur ungestörten Ausgangslage zusätzlich.

~~~text
D_R = Y(R,f) − Y(R,r)
D_F = Y(F,r) − Y(F,f)
~~~

Berechne die beiden Differenzen zuerst je Start. Schätze die
Mittelwerte und zweiseitigen 97,5-%-Perzentilintervalle mit 99.999
Ziehungen ganzer Startfamilien mit Zurücklegen, aufsteigende
Startnummern, NumPy `default_rng(20261230)`. Die zwei Hauptvergleiche
dieser Zusatzstudie bilden eine eigene Familie.

Ein Hinweis auf eine **doppelte Dissoziation** erfordert, dass beide
Untergrenzen positiv sind. Für eine praktisch deutliche Trennung
müssen beide über zehn Prozentpunkten liegen. Berichte auch, bei wie
vielen Starts beide Unterschiede zugleich positiv und zugleich größer
als zehn Punkte sind. Ein Mittelwert über beide Differenzen kann die
zwei Richtungsprüfungen nicht ersetzen. Bei nur einer gesicherten
Richtung bleibt die wechselseitige Spezialisierung offen. Eine
Wirkung auf beiden Aufgaben derselben Richtung kann auf allgemeine
Abhängigkeit hindeuten.

## Ergänzende Zerlegung

Prüfe für r und f je separat nur die gemeinsamen inneren Ziele, nur
die gemeinsamen Ausgänge und alle ausgehenden Kontakte. Sperre außerdem
für beide Zellen zugleich die Kontakte zu den gemeinsamen Zielen.
Die Teilmengen müssen disjunkt sein und zusammen exakt den
Haupteingriff ergeben. Vergleiche bei vollständiger Sperre an A auf
der Validierung mit den bereits gespeicherten Kalibrierungsantworten.
Berichte am Test die erste Ziffer, korrektes Ende, vollständige
Gruppen, die bekannte Regel und nach B beide Aufgabenfamilien. Alle
diese Vergleiche bleiben beschreibend. Sie helfen, den Beitrag der
Ausgabewege von dem der inneren Rückkopplung zu unterscheiden.

Sichere die vollständigen Antworten, Auswahlwerte, Sperren, Kosten
und Prüfsummen. Behandle beschädigte Messungen nach den technischen
Regeln der Hauptstudie. Schließe schwache Leistungen, entgegengesetzte
Wirkungen, kleine Schnittmengen und einen fehlenden Erwerb nicht aus.
Die adaptive API bleibt vollständig außen vor.

[first]: https://github.com/SirGator/Nerva-Token/tree/340af244501e2040b765fa28f90c3fcbe39899c5/docs/benchmarks/recovery/confirmation
[path]: https://github.com/SirGator/Nerva-Token/blob/2515ea30c44d40ae5cf5488013566dbfe41227f5/docs/benchmarks/recovery-case.md
[cal]: https://github.com/SirGator/Nerva-Token/blob/832c6f6deae8c61707d4e9d9bdfbc3227b545d5c/docs/benchmarks/tools/recovery/doses.py
[instrument]: https://github.com/SirGator/Nerva-Token/tree/f1eb83e7ab11d5d199c23de4d46db008e28be27e
