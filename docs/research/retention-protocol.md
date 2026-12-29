# Vorabprotokoll zum Erhalt und Wiedererlernen von Zuordnungen

**Stand vor dem ersten Bestätigungslauf.** Alle bisherigen Beobachtungen
unter 18001 bis 18003 gehören zur Entwicklung. Für die folgenden Festlegungen
gilt die Git-Revision dieser Datei vor dem ersten Training mit 18440 bis
18463. Änderungen werden separat begründet. Die beiden Hauptvergleiche
dürfen nach Öffnung der Prüfdaten nicht ausgetauscht werden.

[Ziel](../understanding-recovery-goal.md) · [Aufgaben und Piloten][acq]
· [Weiterlernen][interference] · [Abruf][retrieval] · [Zeiten][speed]
· [Festgelegte Auswertung][parameters] · [Startprogramm][runner]

## Zwei Fragen

1. **D1.** Bleiben in einem festen Graphen nach der widerspruchsfreien
   zweiten Aufgabe B mehr der zuvor richtigen Regelfragen als Faktenfragen
   erhalten? Bleibt zugleich Transfer auf neue Namen nachweisbar?
2. **D2.** Spart die frühere Erfahrung mit einer bestimmten
   Kategoriezuordnung beim Lernen an neuen Namen mehr Zeit als gleich
   lange allgemeine Vorübung? Wie viel des Vorteils ist schon beim Start
   der Wiederübung sichtbar?

Die Einheit ist eine unabhängig initialisierte Struktur samt den zwei
Welten, allen Kontrollzweigen und den zugehörigen Namenslisten. Es gibt
**24 Einheiten**. Für alle Vergleiche zählt jede einmal. Zusammengehörige
Fragen in einem Modell liefern keine zusätzlichen unabhängigen Starts.

## Festgelegte Daten und Graphen

- Starts 18440 bis 18463 einschließlich, ohne Nachziehen, auf der CPU.
  Die Startnummer bestimmt per getrennten Schlüsseln Topologie,
  Reihenfolge und Paarungen. Die Welten 12 und 21 beginnen bytegleich.
  Bei geraden Starts fragt `!` nach F und `?` nach R, bei ungeraden
  umgekehrt. Bei Rest 0 oder 1 modulo vier gilt M/N für A und S/T für
  die ungeübte Zuordnung. Bei Rest 2 oder 3 wechseln die Paare.
  Damit gibt es je sechs Starts in jeder Kombination. Der erste
  Kategorieport ergibt in Welt 12 `1.` und in Welt 21 `2.`. Für B
  gilt in beiden Welten X → `1.`, Y → `2.`. A′ verwendet U/V, die
  Namensliste von A und eine zweite, zur ersten orthogonale Belegung der
  Fakten. Bei A′ stimmen acht von 16 Namen mit A überein.
- 23 feste Zeichenports je Richtung, 32 innere Zellen, 1.557 Kontakte,
  78 Biaswerte, 78 Gedächtniswerte, drei Koeffizienten des Update-Gates.
  Keine Änderungen der Topologie oder der Zellfunktionen. Der feste
  Zeichenvorrat deckt alle Eingaben ab. Die Auswertung reicht dem Netz
  weder Sollwerte noch Ausgabemasken. Es erzeugt zwei freie Zeichen.
  Erfolg erfordert die korrekte Ziffer und den Punkt.
- 16 Namen je A und B, je acht gesonderte Namen für Validierung, Test
  und kurze Übung. Umkehrungen bleiben zusammen. Von 240 geordneten
  Paaren bekannter Namen dienen 192 dem Training, 16 der Validierung,
  32 dem Test. Bei neuen Namen je 56 geordnete Paare. Eine Gruppe
  umfasst alle vier Belegungen, beide Fragen und beide Welten, also
  16 Antworten. Bei F wird der feste Wert eines Namens abgefragt, bei
  R die Bedeutung seiner aktuellen Kategorie. Für Verweise muss der
  Alias zunächst zum passenden Namen führen. Die Fakten sind balanciert
  und aufgrund der Paarungen strukturiert. Über ein beliebiges
  Einzelwissen außerhalb dieser Grammatik wird keine Aussage getroffen.

## Lernbiografie

Pro Graph werden [29 Zweige][parameters] mit getrennten Zuständen
berechnet. Lokale Rohdaten liegen außerhalb von Git. Die kompakten
Archive enthalten Prüfsummen, Rohantworten, Pläne, Kurven und Messkosten.

| Stand | Übung und Dauer |
|---|---|
| C0 | Initialer Graph mit festgelegten Ports und neuem Optimierer |
| CA | `late` 48 Durchgänge, 12.288 Updates zu 24 Beispielen, 294.912 Beispiele und 589.824 Zielzeichen |
| CAB | Gleicher Lernplan, B mit acht Durchgängen, 2.048 Updates, 49.152 Beispiele und 98.304 Zielzeichen |
| CI | Unabhängige eingefrorene Kopien von CA und CAB. Die Referenz spielt alle B-Eingaben samt erstem Antwortzeichen ohne Update ein und beginnt die Prüfung in Ruhe. |
| CA2 | Ab CAB, nur B, A′ gefolgt von B oder C0 dieselbe vollständige A-Übung. Die Kurve ab C0 ist der Ersterwerb. |
| Abstand | Ab CA2 des CAB-Zweigs nochmals B zum selben Budget. A und B wieder prüfen. |

Der `late`-Plan verwendet zuerst ein Viertel reine Regelübung und danach
zwei Viertel mit drei Faktenbatches je Regelbatch. Bis dahin stehen
verschiedene Kategorien an beiden Namen. Im letzten Viertel folgen
alle Belegungen mit direkter und indirekter Frage für beide Fähigkeiten.
A enthält pro Fähigkeit 129.024 direkte und 18.432 indirekte Fragen.
Jede gepaarte Frage hat dieselbe Häufigkeit für F und R. Die zeitliche
Abfolge vor dem letzten Viertel unterscheidet sich. Bei jedem Zeichen
vergeht ein Takt, vor der ersten Antwort zwei zusätzliche Takte.
Lernrate 0,005 mit vorhandener Phasensteuerung. Grenzen bei einem Viertel
und der Hälfte. Der Zustand wird vor dem ersten und nach jedem
Sechzehntel gesichert. Die vorherige Messung, die Grenze und die nächste
Messung markieren den Übergang.

Im Hauptversuch beginnen Optimierer und Phasenzähler in allen neuen
Lernabschnitten gemeinsam von vorn. Die natürliche Fortsetzung der
Feinabstimmung wird nach A und nach AB getrennt gemessen. Weitere
Vergleiche bei gleichem B-Budget sind A mit unveränderten Zielen,
Erkennen eines ersten Zeichens bei disjunkten Eingangsports und
unveränderter Ausgabelänge, unmarkiertes Überschreiben nur der Fakten
oder nur der Regel sowie zwei Varianten mit 1/8 erneuter A-Übung.
Verteilt und geblockt enthalten dieselben Batches, in jeder Phase in
gleicher Reihenfolge je Aufgabe, mit demselben letzten A und demselben
Abstand zum nächsten Phasenwechsel oder Ende. Der unabhängige Zweig ist
leichter und teilt die Antwortports. Er kontrolliert die Zahl der
Lernschritte, die Formate und die Ausgabe, nicht die Schwierigkeit.

## Hauptvergleich D1

Sei E der Anteil der an CA richtigen Antworten, die auch am festen
Endpunkt nach B richtig sind. Auf dem **Test** gibt es 512 direkte
Antworten je F und R zu denselben Namen und Anordnungen. Pro Start gilt

~~~text
D1 = (E_R − E_F) nach B − (E_R − E_F) nach denselben Eingaben ohne Lernen
~~~

Die zweite Klammer muss bei frischer Sitzung null sein. Stimmen native
und unabhängige Ausgabe oder die Scheinkontrolle nicht überein, ist das
ein technischer Fehler. Berichte Einzelübergänge, vollständige Gruppen,
gemeinsame Ausgangstreffer, Boden- und Deckeneffekte und die Quote auf
896 neuen Regelantworten separat. Bei beiden richtigen Ausgaben ordne
die Paare zusätzlich nach dem Abstand zum stärksten falschen ersten
Zeichen. Vergleiche auch Paare mit höchstens 0,5 Logitpunkten Abstand
zwischen den beiden Ausgangsmargen. Leere Mengen bleiben unbestimmt.

Ein Erwerb auf Validierung verlangt für F, R und R neu jeweils ≥90 %
Einzelantworten und ≥25 % Gruppen. Für einen dokumentierten Verlust von
R neu muss diese Fähigkeit die Schwellen an CA erreichen, an CAB
mindestens eine unterschreiten und mindestens 20 Prozentpunkte an
Gruppenerfolg verlieren. Für F, R und Verweise dieselbe Prüfung mit ihren
jeweiligen Zielen. Die übrigen Fälle bleiben als unvollständiger Erwerb,
Teilrückgang oder Erhalt sichtbar. B gilt als gelernt, wenn seine
Einzelquoten für F, R und R neu jeweils ≥85 % betragen und ≥10 % der
neuen Regelgruppen vollständig gelingen. Der geringere Anspruch an B
berücksichtigt dessen sechsfach kürzeres Budget. Die Einzelquoten liegen
über den 75 % der einfachen Positionsstrategie.

Der [Pilot][interference] erreichte in allen drei Starts die Kriterien
für A, in zwei auch die für B. Die drei Einzelunterschiede ohne
Scheinkorrektur waren +33,0, +15,9 und +13,5 Prozentpunkte. Für ganze
Gruppen lagen beide Aufgaben am Boden. D1 misst deshalb Einzelerhalt.
**Einen Nachweis stabilerer übertragbarer Beziehungen** erlaubt ein
positives D1 allein nicht. Dazu muss in mehr als der Hälfte der
A-erfolgreichen Starts B gelernt sein und auf dem Test von A nach B
gleichzeitig R neu ≥90 % Einzelantworten und ≥25 % Gruppen erreichen.
Berichte den gemeinsamen Zähler und Nenner und die Differenz im
Teilkollektiv mit gelerntem B. Bei gegensätzlicher Richtung dort oder
auf gemeinsam richtigen Fragen bleibt die Behauptung offen.

## Hauptvergleich D2

Ab CAB, nur B, A′ gefolgt von B und C0 beginnt je eine Kopie mit einer
kurzen Übung aus 512 Updates. Die drei Varianten verwenden eingeübte
A-Fragen, die alte A-Zuordnung auf acht bisher ungeübten Namen oder die
noch ungeübte Kategoriezuordnung auf denselben acht neuen Namen. Direkte
und indirekte Regelfragen wechseln. Keine Faktenfrage liefert einen
Zielwert. Die zwei letzteren Varianten unterscheiden sich nur in den
Kategoriezeichen. Der abstrakte Vorgang des Bindens bleibt gleich.
Das prüft spezifische Erfahrung mit einer Zuordnung innerhalb derselben
Grammatik.

Die Zahl bereits gesehener Beispiele bei jeder Messung ist 24 mal die
Updatezahl. Die [verdichteten Messpunkte][grid] in Updates sind
0, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 384 und 512.
T ist die Beispielzahl am Beginn der ersten Folge aus zwei
aufeinanderfolgenden erfolgreichen Validierungen. R neu erfordert
gleichzeitig ≥90 % Einzelantworten und ≥25 % Gruppen. 14 von 56 vollständigen
Gegenproben verlangen einen Erfolg an mehreren Namen. Dieselben absoluten Grenzen gelten für die direkten
Fragen in der langen Kurve. Für Verweise gelten explorativ ≥85 % und
≥10 % wegen ihrer niedrigeren Erwerbsrate. Ohne bestätigte Serie zensiere
am vorletzten Zeitpunkt, also nach 9.216 Beispielen im kurzen und 276.480
im langen Versuch. Verwende die auf diesen Horizont begrenzte Zeit W.
Eine bestätigte Serie ab null hat W = 0. Berichte je Zweig die
Zielerreichung, die mittlere begrenzte Wartezeit und die normalisierte
Trapezfläche über den gesamten beobachteten Bereich.

~~~text
V(Zustand) = W(neue Zuordnung, neue Namen) − W(alte Zuordnung, neue Namen)
D2 = V(CAB) − V(A′ gefolgt von B)
~~~

Die Dauer ab einem frischen Netz ist die Referenz für die absolute
Ersparnis. Relative Ersparnis nur auf beobachteten Zeitpaaren mit
positiver Erstlernzeit. Zeige zusätzlich V für nur B und C0. Im
[Zeitpiloten][speed] betrug D2 an einem Start +4.608 Beispiele. Die
Schwelle für ganze Gruppen allein verändert das Bild. Berichte als
Empfindlichkeitsprüfung auch 50 % Gruppen allein und 90 %
Einzelantworten allein. Ergänze Endwerte auf dem Test und bei acht
unberührten Namen mit doppeltem Buchstaben. Der Test bleibt vom
Erfolgskriterium auf der Validierung getrennt. Prüfe den Abstand zum
eigenen CA und die Kosten für B.

Ein positiver Zeitunterschied kann schon aus Restleistung bei null
Beispielen stammen. Berichte den um die tatsächliche Anfangshöhe
bereinigten Flächenzuwachs je Kurve und Wiederholungen mit höchstens
fünf Prozentpunkten Ausgangsunterschied zwischen alt und neu. Für den
gepaarten Teilvergleich müssen beide Vorbehandlungen dieses Kriterium
erfüllen. Berichte die Größe der Teilmenge. Ohne ausreichenden
gemeinsamen Ausgangsbereich bleibt die Trennung von Restleistung und
schnellerem Neuerwerb offen.

## Unsicherheit und Entscheidungsregeln

Die Mittelwerte der beiden Hauptkontraste erhalten zweiseitige
97,5-%-Perzentilintervalle mit 99.999 Ziehungen ganzer Starts mit
Zurücklegen. Verwende NumPy `default_rng(20261230)` auf den sortierten
Startnummern. Diese Bonferroni-Aufteilung begrenzt die nominelle
gemeinsame Irrtumswahrscheinlichkeit für zwei Vergleiche auf 5 %.
Berichte alle Starts und ergänzend die Teilmenge mit belegtem Erwerb,
Verlust und gelerntem B. Die Teilmenge zählt als Beschreibung.
Alle weiteren Intervalle sind deskriptive 95-%-Intervalle, jeweils
über vollständige gepaarte Starts. Bei nur einem auswertbaren Start
gibt es keine Schätzung der Streuung. Bei konstanten Ergebnissen ist
ein Punktintervall des Resamplings kein Populationsbeweis.

- Kleinster relevanter Effekt und symmetrische Äquivalenzgrenze für D1
  sind zehn Prozentpunkte. Das entspricht einem Unterschied von etwa
  einer unter zehn bereits beherrschten Fragen und knapp der Hälfte
  des Pilotmittels. Für D2 sind es 1.536 Beispiele, zwei Intervalle
  der ersten groben Messung und ein Sechstel des begrenzten Horizonts.
- Ein Intervall vollständig über der positiven Grenze belegt einen
  praktisch relevanten Vorteil unter den Messbedingungen, eines
  vollständig unter der negativen Grenze den umgekehrten Befund.
  Liegt es vollständig innerhalb der Grenzen, sind größere Effekte
  unter diesen Bedingungen nicht gestützt. Andernfalls bleibt die
  praktische Relevanz offen. Berichte die Richtung relativ zu null
  getrennt. Eine Schranke für D2 ist keine Schranke für die Menge
  noch gespeicherter Information.
- Die beobachtete Streuung von D1 war 10,6 Punkte. Selbst mit 20
  Punkten angenommener Streuung ergibt die Planungsnäherung
  `2,24 × 20 / √24` etwa 9,1 Punkte halbe Intervallbreite. Ein
  Zeitpilot erlaubt keine belastbare Varianzschätzung für D2.
  Bei einer Streuung von 4.000 Beispielen wären es ungefähr 1.829.
  Ein unentschiedenes Resultat ist möglich. Es gibt keine nachträgliche
  Vergrößerung der Stichprobe aufgrund der beobachteten Richtung.
- Schwache Leistungen, vorzeitiger Punkt, falscher Abschluss,
  Nichterwerb, keine verlorenen Fälle und Zensierung sind keine
  technischen Ausschlussgründe. Fehlende IDs, beschädigte Dateien,
  nicht endliche Werte, falsche Dosen oder abweichende Wiederholung
  lösen eine technische Prüfung aus. Wiederhole denselben Start und
  dieselbe Bedingung ab dem letzten belegten Zustand. Wenn nicht
  behebbar, dokumentiere den Ausfall und den Nenner. Bei einem
  systematischen Messfehler setze die Deutung aus.

## Ergänzende Diagnose ohne Zieltraining

1. Prüfe an eingefrorenen Kopien erneutes Laden, gleich lange Ausführung
   ohne Lernupdate, Fortsetzung nach einem fremden Prompt ohne Antwort,
   passende, fremde und inhaltslose Präfixe, einen zusätzlichen Trenner,
   Pausen von 0, 1, 4, 16 und Ausgabewartezeiten von 0, 1, 2, 3, 4, 8
   Takten. Vergleiche Aktivitätsreset, Spurreset, beides sowie je
   separat ausgeschaltetes Lesen und Schreiben. Berichte pro Einzelhilfe
   an A und B, welche früher verlorenen IDs zurückkehren, welche
   gehaltenen oder neu gewonnenen ausfallen und welche erstmals gelingen.
   Kein nachträglicher Wechsel der Hilfe je Frage.
2. Vergleiche Gewichte, lokale Bias- und Gedächtniswerte und die drei
   Gate-Koeffizienten als getrennte Gruppen, alle Zellwerte zusammen
   und die vollständige Rückübertragung in beiden Richtungen. Eigenwerte
   sind die Scheinkontrolle. Vollständige Rückübertragung muss den
   Spender reproduzieren. Technische Wiederherstellung ist zusätzliche
   Information. Kontrolliere die natürliche Abrufhilfe außerdem an C0,
   nur B und A′ gefolgt von B.
3. Zähle für direkt verlorene Fragen mit unterschiedlichen Zielwerten
   nur dann eine Rekonstruktion, wenn auch der Wechsel des
   Verweisziels gelingt. Entferne den Verweis, ersetze ihn durch einen
   irrelevanten Namen oder spiele beide widersprechenden Verweise ein.
   Ergänze eine zweistufige Kette, alte Fakten über Verweise und
   neue Kombinationen aus einer A- und einer B-Kategorie.
4. Miss an CA und CAB drei reproduzierbare Zufallsziehungen pro Stärke.
   Sperre 0, 16, 32, 78, 156 Kontakte. Gib acht inneren Zellen im
   ersten freien Takt einen zufällig vorzeichenbehafteten Strom mit
   Betrag 0, 0,025, 0,1, 0,4 oder 1,6. Ändere den gemeinsamen
   Gate-Bias um 0, ±0,03125, ±0,125 oder ±0,5. Berichte getrennte
   Kurven je Richtung, normierte Flächen und erste Stärke mit
   weniger als 80 % erhaltenen Gruppen. Kein Überschreiten wird als
   solches ausgewiesen. Wähle auf der A-Validierung je Graph die
   wirksamsten ein, zwei und vier inneren Zellen anhand der Einbuße
   für die neue Regel relativ zu F bei Ausfall der ausgehenden
   Kontakte. Vergleiche auf dem Test mit gleich vielen zufälligen
   Zellen ähnlicher Polarität, Aktivität, Gewicht und Grad. Prüfe auch
   B und die Gegenwirkung auf F. Die Zielauswahl bleibt unabhängig
   von Testantworten.
5. Erfasse Logits und Aktivität vor der ersten Antwort. Kalibriere eine
   lineare Ridge-Auslese mit zentrierten 32 Innenaktivitäten und
   Einheitsstrafe auf den ersten 32 geübten geordneten Paaren,
   getrennt nach Fragetyp. Vergleiche an CAB die eingefrorene
   CA-Auslese, eine Neukalibrierung, permutierte Ziele und eine
   Kalibrierung an C0. Messbar enthaltene Information und native
   Nutzung sind getrennte Befunde.

Die [Ausführung][runner] erfolgt mit dem CPU-Programm aus
[Token ae583f6][engine] und den [Skripten e9c6278][scripts].
Das [Instrument f1eb83e][instrument] reproduziert die Referenz auf
unveränderten Kopien. Die Framework-Quelle entspricht [NERVA 5f3adc7][base].
Der zweite Aufgabentyp erhält nach Auswertung der ersten Form ein eigenes
Protokoll mit neuen Starts. Die adaptive API bleibt vollständig außen vor.

~~~sh
python3 -B docs/benchmarks/tools/recovery_confirm.py "$root" --describe
python3 -B docs/benchmarks/tools/recovery_confirm.py "$root" --binary "$training" --jobs 6
~~~

[acq]: https://github.com/SirGator/Nerva-Token/blob/e9c627850e3a9f8873878348e3282ce9e877072c/docs/benchmarks/recovery-acquisition.md
[interference]: https://github.com/SirGator/Nerva-Token/blob/e9c627850e3a9f8873878348e3282ce9e877072c/docs/benchmarks/recovery-interference.md
[retrieval]: https://github.com/SirGator/Nerva-Token/blob/e9c627850e3a9f8873878348e3282ce9e877072c/docs/benchmarks/recovery-retrieval.md
[speed]: https://github.com/SirGator/Nerva-Token/blob/e9c627850e3a9f8873878348e3282ce9e877072c/docs/benchmarks/recovery-speed.md
[parameters]: https://github.com/SirGator/Nerva-Token/blob/e9c627850e3a9f8873878348e3282ce9e877072c/docs/benchmarks/tools/recovery/confirmation.py
[grid]: https://github.com/SirGator/Nerva-Token/blob/e9c627850e3a9f8873878348e3282ce9e877072c/docs/benchmarks/tools/recovery/history.py
[runner]: https://github.com/SirGator/Nerva-Token/blob/e9c627850e3a9f8873878348e3282ce9e877072c/docs/benchmarks/tools/recovery_confirm.py
[engine]: https://github.com/SirGator/Nerva-Token/tree/ae583f6
[scripts]: https://github.com/SirGator/Nerva-Token/tree/e9c627850e3a9f8873878348e3282ce9e877072c
[instrument]: https://github.com/SirGator/Nerva-Token/tree/f1eb83e7ab11d5d199c23de4d46db008e28be27e
[base]: https://github.com/SirGator/NERVA/tree/5f3adc71fa04ccbeb41382b559caef0af9703c8c
