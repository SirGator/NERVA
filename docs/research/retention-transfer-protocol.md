# Zusatzprüfung der Wiederkehr auf gemischten Namenspaaren

## Frage und Status

Erreicht ein Graph das Lernziel zweimal auf der Validierung, kann er
zu genau diesen Zeitpunkten die Zuordnung auch auf neue Kombinationen
übertragen? Und bleibt dieser Erfolg am Ende der Übung bestehen?

Dies ist eine **ergänzende, beschreibende Prüfung** der gespeicherten
Modelle. Die [Hauptstudie](retention-protocol.md) läuft bereits.
Die [ersten Blöcke][first], der [Einzelfall][case] und die
[Entwicklungsversuche der zweiten Grammatik][pilot] sind bekannt.
Die neue Kombination der beiden Namensarten in einem Prompt wurde
bisher in keinem dieser Versuche geprüft. Diese Festlegung geht
der ersten Messung auf dieser Kombination voraus. Dieselben
Startfamilien werden wiederverwendet. Das ist keine zusätzliche
unabhängige Stichprobe. Die Hauptkriterien, Daten, Lernzweige und
Auswertungszeitpunkte bleiben unverändert.

## Was ein neuer Fall ist

Nimm die acht aus der jeweiligen Namensliste für den Test reservierten
Zweibuchstabennamen und die acht verdoppelten Buchstaben AA bis HH.
Die bisherigen Abfragen kombinieren innerhalb einer Liste. Erzeuge
jetzt alle 64 Paare **zwischen** den Listen in beiden Reihenfolgen.
Jede Anzeige enthält genau einen normalen und einen verdoppelten
Namen. Stelle zu jeder Anordnung beide möglichen direkten Regelfragen
für alle vier Belegungen in beiden Lernwelten. Die abgefragte Position allein
bestimmt die Ziffer nicht. Beide Namen haben in beiden
Positionen und mit beiden Kategorien dieselbe Häufigkeit.

Pro Modellstand hat jede Welt 1.024 Fragen. Pro Start entstehen 2.048
Antworten und 128 Gruppen von je 16 Antworten. Verlange wie zuvor
Ziffer und Punkt. Keine Verweise und keine Faktenziele für ungeübte
Namen. Prüfe jede Frage mit dem jeweiligen unabhängigen Interpreter.
Kontrolliere, dass die früheren Übungen und die bisherigen Tests weder
diese Anordnungen noch die gemischten Prompts enthalten. Die
Einzelbestandteile sind aus den anderen Tests bekannt. Es wird keine
Unabhängigkeit von Buchstaben, Einzelwörtern oder Startgraphen behauptet.

## Zustände vorab festlegen

Verwende den nativen, freien CPU-Ausgabepfad der [ersten Messung][engine]
mit zwei Antwortzeichen und zwei Wartetakten. Jede Frage beginnt
in einer frischen Sitzung. Keine Parameter werden während der Prüfung
geändert. Jede Modellkopie muss vor und nach der Messung denselben
Fingerabdruck wie ihr gespeicherter Export haben.

- Erste Grammatik, alle Starts 18440–18463. Prüfe die 17 gespeicherten
  Zeitpunkte von A, AB, den zwölf kurzen Übungen und den vier
  zusätzlichen vollständigen A-Übungen ab AB, nur B, A′ mit B und
  der natürlichen Fortsetzung ab AB. Ergänze die 17 Stände des
  späteren B-Abschnitts nach erneutem vollständigem A-Lernen.
- Zweite Grammatik, nach eigener Festlegung der unabhängigen Starts.
  Übernimm A, AB, den ergänzenden längeren B-Abschnitt und die zwölf
  kurzen Übungen. Start 18704 dient vorab nur der technischen Probe.
- Die kurze Übung der unbekannten Kategoriezuordnung erhält genau
  deren Kategoriezeichen in der Prüfung. Die beiden anderen kurzen
  Übungen und alle langen Verläufe erhalten die früheren A-Zeichen.
  Berichte getrennt. Es wird keine Übung aufgrund früherer Leistung
  ausgewählt oder wiederholt.

## Entscheidung und Grenzen

1. **Vorgegebener Zeitpunkt.** Bestimme den ersten bestätigten
   Zeitpunkt allein mit der ursprünglichen Validierung. An derselben
   Stelle und ihrem unmittelbar folgenden Punkt muss die zusätzliche
   Probe an beiden Stellen ≥90 % Einzelantworten und ≥25 % Gruppen
   erreichen. Zähle für jede Vorgeschichte und Übung, wie oft das
   gelingt, wie oft das Validierungsziel vorher erreicht wurde und
   wie oft der Erfolg auf der Zusatzprobe zusätzlich am Endpunkt
   vorliegt. Bei fehlender gültiger Serie auf der Validierung ist die
   bedingte Prüfung nicht definiert. Berichte auch den gemeinsamen
   Anteil an allen Starts.
2. **Gesamte Kurve.** Berechne zusätzlich auf den gemischten Paaren
   die erste bestätigte Zielzeit auf demselben Raster. Verwende
   dieselbe Zensierung bei 9.216 kurzen beziehungsweise 276.480
   langen Beispielen. Das entspricht dem letzten möglichen Beginn
   einer Zweierserie. Weise Starts ohne beobachteten Beginn separat aus.
   Eine fehlende Serie ist keine Aussage darüber, ob das Ziel nach
   mehr Übung erreichbar wäre. Wiederhole die Differenz der
   Zeitvorteile D2 mit diesem Maß und zeige ihre Abweichung vom
   ursprünglichen D2 gepaart je Start.
3. **Kontrollen.** Berichte die gemischten Aufgaben an A und nach B
   auch dann, wenn die Regel schon auf der ursprünglichen Validierung
   scheitert. Prüfe am Anfang und Ende der kurzen Übung den Anteil
   richtiger Einzelantworten getrennt nach erfragter Namensart und
   Position. Ein Graph, der stets nur auf eine einzige Namensart
   achtet, kann an den gegenläufigen Aufgaben scheitern.
4. **Unsicherheit.** Mittelwerte und Anteile erhalten beschreibende
   95-%-Intervalle über vollständige Startfamilien nach der Methode
   der Hauptstudie. Bei bedingten Anteilen verwende nur die betreffenden
   Starts und nenne den Nenner. Keine Mittelung über Zeitpunkt,
   Welt oder Einzelantwort als unabhängige Beobachtung. Bei leerem
   Nenner bleibt der Anteil offen.

Diese Prüfung unterscheidet ein Erreichen der Validierungsschwelle
von der gleichzeitigen Anwendung in anderen Kombinationen. Ein
Scheitern kann ebenso durch die neue Verteilung der Schreibweisen
oder durch die Reihenfolge der Zeichen entstehen. Selbst ein Erfolg
belegt keine allgemeine Sprachfähigkeit. Die adaptive API bleibt
ausgeschlossen.

[first]: https://github.com/SirGator/Nerva-Token/tree/a11cd8cdb6fdcdfafc578fd909d45acc8026cb05/docs/benchmarks/recovery/confirmation
[case]: https://github.com/SirGator/Nerva-Token/blob/2515ea30c44d40ae5cf5488013566dbfe41227f5/docs/benchmarks/recovery-case.md
[pilot]: https://github.com/SirGator/Nerva-Token/blob/787a6cb9046ccf281330938377cecf769598f85b/docs/benchmarks/recovery/assignments/README.md
[engine]: https://github.com/SirGator/Nerva-Token/tree/ae583f6389a89c6a87726f587718945393ca75a8
