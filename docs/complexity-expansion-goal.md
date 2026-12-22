/goal NERVA – Systematischer Komplexitätsausbau für Token und Sensory

## Auftrag

Entwickle NERVA Token und NERVA Sensory zu integrierten Forschungsmodellen,
die mehrere Fähigkeiten in einer Aufgabe einsetzen. Steigere Netzkapazität,
Eingabe- und Umgebungsvielfalt sowie Aufgabenkomplexität schrittweise.
Bestimme experimentell, bei welchen Kombinationen sich übertragbare
Fähigkeiten zeigen und wo Leistung, Gedächtnis oder Handlungssteuerung einbrechen.
Beginne mit ausführbaren Aufgaben und untersuche beobachtete Engpässe gezielt.

Arbeite in `NERVA` am gemeinsamen Graphen, an neuronalen und synaptischen
Mechanismen sowie an den Laufzeiten. Sprachmodellspezifische Arbeit gehört in
`Nerva_Tokens`, Baby-1 und seine virtuelle Umgebung in `NERVA_Modell`,
Formalisierungen in `NERVA_Math`. Prüfe vor Änderungen den tatsächlichen
Repository-Stand, vorhandene Experimente und wiederverwendbare Checkpoints.
Nutze dieselbe Implementierung des neuronalen Kerns und prüfe bei Änderungen
am Framework beide Integrationen.

## Komplexitätsdimensionen

| Dimension | Variablen und Kontrollen |
| --- | --- |
| Netzwerkgröße | Neuronen, Synapsen, Dichte und trainierbare Parameter getrennt zählen. Referenzgrößen beibehalten, zwischen Modellgrößen die Trainingsbudgets ausweisen. |
| Neuronale Dynamik | Vorhandene Dynamik gegen mehrere trainierbare Zeitskalen und wiederverwendete Verarbeitungsschritte prüfen. Effektive Rechentiefe erfassen. |
| Synapsen | Gewichte und Gates gegen optionale, zurücksetzbare Speicherzustände vergleichen. Gemeinsame oder faktorisierte Zustände gegen individuelle Zustände ablatieren. |
| Eingaben und Umgebung | Quellen, Objekte, Reizvielfalt, Mehrdeutigkeit und Störungen kontrolliert steigern. |
| Aufgaben | Teilfähigkeiten zunächst einzeln messen und dann in Aufgaben mit überprüfbaren Abhängigkeiten kombinieren. |
| Zeitliche Abhängigkeit | Verzögerung, Überschreibungen, Interferenz und Kontextwechsel separat variieren. Speichererhalt und tatsächliche spätere Nutzung messen. |

## NERVA Token

Erhalte den autoregressiven Inferenzvertrag. Fixiere trainierte Parameter und
Topologie während regulärer Inferenz. Temporäre neuronale und synaptische
Zustände gehören zur jeweiligen Sitzung und müssen zurücksetzbar sein.
Begrenze Generierung und interne Rechentiefe explizit.

| Stufe | Integrierte Aufgabe und Nachweis |
| --- | --- |
| 1 · Muster und Sprache | Referenz für Grammatik, Wortbeziehungen und Textvorhersage mit getrennten Textsplits und freier Generierung sichern. |
| 2 · Kontext und Gedächtnis | Mehrere Schlüssel-Wert-Zuordnungen unter Ablenkung speichern, einzelne Werte überschreiben und den gültigen Stand verzögert abrufen. Variable Antwortlänge und gelerntes Endtoken getrennt von der Inhaltsgenauigkeit messen. |
| 3 · Wissen und Zusammenhänge | Aus mehreren kurzen Quellen eine Antwort ableiten. Quellenreihenfolge, widersprüchliche Angaben und irrelevante Passagen kontrollieren. Die Antwort muss sich bei einer gezielten Änderung der Belegstelle passend ändern. |
| 4 · Logik und Schlussfolgerung | Mehrere Regeln auf Text-, Mathematik- und Programmieraufgaben anwenden. Korrektheit über überprüfbare Endergebnisse und Tests messen. |
| 5 · Abstraktion und Transfer | Bekannte Teilfähigkeiten auf zurückgehaltene Vorlagen, neue Regelkombinationen und längere Abhängigkeitsketten übertragen. |
| 6 · Komplexe Problemlösung | Planen, Zwischenergebnisse prüfen und Fehler innerhalb eines festen Budgets korrigieren. Feste und adaptive Rechentiefe bei gleichem Budget vergleichen. |

Starte bei Stufe 2. Kombiniere verzögertes Mehrfachspeichern, selektives
Überschreiben und freien Abruf in einem Benchmark für den vorhandenen Backbone.
Verwende geordneten und assoziativen Abruf als Kandidaten und führe einen
Lauf ohne zusätzlichen Speicher aus. Vergleiche passende mit vertauschten
Präfixen gleicher Länge bei identischem jüngstem Kontext. Werte Kopierfehler,
veraltete Werte, Abbruchposition und Zustandsspeicher getrennt aus. Verwende
danach zusammenhängende Textaufgaben und mindestens einen modernen
Decoder-only-Transformer als Referenz. Wähle Modellgrößen im Bereich 5–20 Mio.
für aussagekräftige Vergleiche. Nutze kleinere Modelle für schnelle
Funktionsprüfungen. Wende für größere Läufe die bestehende
[Token-Skalierungsroadmap](https://github.com/SirGator/Nerva-Token/blob/main/docs/scaling-roadmap.md) an.

## NERVA Sensory

Entwickle Sensory mit lokalen Lernregeln kontinuierlich im vollständigen
Debian-Desktop und in echten Anwendungen. Verwende Baby-1 für kontrollierte
Experimente und Fehleranalysen. Die Umgebung darf Aufgaben und Rückmeldungen
bereitstellen. Wahrnehmung, Handlungsauswahl, Adaption und Exploration müssen
über das Modell laufen.
[Sensory-Forschungsplan für Debian](https://github.com/SirGator/NERVA_Modell/blob/c2cc979/research/SENSORY_DESKTOP_RESEARCH.md)

| Stufe | Umgebung | Nachweis |
| --- | --- | --- |
| 1 | Einzelne Reize | Gelernte Assoziation nach Positionswechsel wiederverwenden. |
| 2 | Bewegliche Objekte | Objekt verfolgen und zur passenden Zeit handeln. |
| 3 | Interaktive Objekte | Mehrere unterschiedliche Wirkungen entdecken und gezielt erneut auslösen. |
| 4 | Veränderliche Umgebung | Auf verlegte oder geänderte Wirkungen reagieren und alte Zuordnungen aktualisieren. |
| 5 | Mehrstufige Aufgaben | Mehrere Handlungen in richtiger Reihenfolge ausführen und nach Unterbrechungen fortsetzen. |
| 6 | Virtueller Desktop | Ein erlerntes Werkzeug in einer neuen lokalen Aufgabe einsetzen. |
| 7 | Anwendungen in der VM | In vorbereiteten Szenarien Browser, GIMP, Blender oder VS Code bedienen und mehrere Werkzeuge für eine Aufgabe kombinieren. |
| 8 | Offene virtuelle Welt | Selbstständig erkunden und erworbene Fähigkeiten in wechselnden Situationen wiederverwenden. |

Starte im Debian-Desktop mit der Orientierung und kombiniere Dateimanager
und Texteditor. Stelle lokale Quellen bereit und prüfe später die Anwendung
ihres Inhalts in einem anderen Kontext. Verwende bewegliche und interaktive
Objekte in Baby-1, um die bei der Desktop-Nutzung beobachteten Motorik-
und Lernprobleme kontrolliert zu reproduzieren. Erfasse wirkungslose
Handlungen am Rand, Zweierzyklen, den Abstand zwischen Klicksignal und
Handlungsauswahl, übersehene Klicks, Zeit bis zur Entdeckung und Erfolg beim
Wiederverwenden. Vergleiche bestehende Regulation, eine gezielte Änderung
der lokalen Regulation und eine budgetgleiche Zufallsreferenz. Nutze
Modellzeitfenster von 10 Minuten und einer Stunde für die erste Stufe.
Prüfe 6 und 24 Stunden auf Gedächtniserhalt und kontinuierliches Lernen,
sobald der einstündige Lauf reproduzierbar ist.

## Versuchsdesign und Mathematik

- Fixiere vor dem Hauptversuch Hypothese, primäre Metrik, Vergleichsbudget,
  Freigabekriterium und Abbruchbedingung. Nutze für belastbare Aussagen mindestens
  drei gepaarte Seeds. Bewahre Checkpoints und reproduzierbare Referenzstände.
- Erhöhe im integrierten Modell mehrere Dimensionen. Isoliere ihre Beiträge
  mit einer kleinen faktoriellen Gegenprobe. Kreuze zuerst Ausgangs- und erhöhte
  Modellkapazität mit einfachen und kombinierten Aufgaben. Halte die Umgebung
  konstant. Prüfe Umgebungsvielfalt anschließend bei gleicher Aufgabe. Beziehe
  gemeinsame Änderungen und Ablationen mit ein, wenn Wechselwirkungen im
  Ergebnis sichtbar werden.
- Halte Token-Trainings-, Validierungs- und Testdaten getrennt. Halte bei Sensory
  unabhängige Layouts, Objektfolgen und Wirkungszuordnungen für den Transfer
  zurück. Führe Hyperparameterwahl und Modellselektion auf Validierungsfällen durch.
- Berichte Erfolgsquote und Streuung je Schwierigkeitsstufe sowie Verlust,
  Sprachqualität oder Verhaltensmetriken je Strang. Miss Trainings- und
  Inferenzarbeit, Latenz, Speicher, Umgebungsinteraktionen und Modellzeit.
  Vergleiche bei gleichen Zieltoken- beziehungsweise Interaktionsbudgets und
  weise Unterschiede im gemessenen Rechenaufwand aus.
- Verwende `P(Erfolg) = f(N, S, D, M, K)` als empirisches Modell. `N` und `S`
  zählen Neuronen und Synapsen, `D` misst tatsächlich ausgeführte Schritte,
  `M` beschreibt Speicherkapazität und `K` die expliziten Aufgabenmerkmale.
  Erfasse für `M` den belegten Speicher und den abrufbaren Inhalt separat.
  Beschreibe `K` zunächst durch Objekt- oder Schlüsselanzahl, Verzögerung,
  Interferenz, Quellenanzahl und Abhängigkeitstiefe. Schätze Leistungsgrenzen
  samt Unsicherheit auf gemessenen Bereichen.
- Formalisiere in Lean bei konkretem Bedarf notwendige oder hinreichende
  Bedingungen, etwa die Erreichbarkeit von Handlungsfolgen, die Kapazität
  eines Speichers oder die obere Grenze einer Rekurrenz. Unterscheide Annahmen,
  formal bewiesene Eigenschaften, empirische Befunde und offene Hypothesen.
  Prüfe die Zuordnung zwischen Lean-Modell und Rust-Mechanismus.

## Arbeitsreihenfolge und Abschluss

1. Sichere beide Referenzen und erfasse anhand der bestehenden Berichte
   und Logs den letzten reproduzierbaren Stand.
2. Implementiere beide ersten kombinierten Aufgaben mit Kontrollarmen und
   automatischer Auswertung. Prüfe Aufgaben und Metriken mit Tests und
   reproduzierbaren Seeds.
3. Führe die ersten gepaarten Läufe aus. Dokumentiere getrennt, welche
   Teilfähigkeiten vorhanden sind, wo ihre Kombination scheitert und welche
   Engpässe sich in Ablationen bestätigen.
4. Behebe den wichtigsten bestätigten Engpass je Strang. Prüfe die Änderung
   auf zurückgehaltenen Aufgaben und führe die Referenzregressionen erneut aus.
5. Erhöhe die Komplexität nach den vorab festgelegten Kriterien. Dokumentiere
   Ergebnisse, Laufzeit, Hardware, Datenstände, Commits, Ressourcen und
   Blocker. Aktualisiere beide Forschungsroadmaps.

Arbeite in kleinen, nachvollziehbaren Paketen. Führe die relevanten Rust-Tests,
Clippy, Lean-Builds und CPU-/GPU-Benchmarks aus. Committe und pushe überprüfte
Pakete regelmäßig. Das erste Ziel ist erreicht, wenn beide integrierten
Aufgaben über mehrere Seeds und zurückgehaltene Fälle reproduzierbar
ausgewertet sind, die Kontrollversuche einen Leistungsgewinn oder einen
konkreten Engpass belegen und die Freigabe der nächsten Stufe dokumentiert ist.
Die höheren Stufen bleiben Teil der Roadmap.
