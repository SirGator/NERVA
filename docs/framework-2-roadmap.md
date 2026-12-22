# NERVA Framework 2.0

NERVA bleibt ein gemeinsames Forschungsframework für ereignisbasiertes
Sensory und iterative, alternative Sprachmodelle. Bestehende Zellphysik,
Graphen, Lernregeln und Laufzeiten bleiben die Implementierungsbasis.
Die [Framework-Roadmap](framework-roadmap.md) hält den bisherigen
gemeinsamen Stand fest.

## Entwicklungsprioritäten

Das [Codex-Goal für den Komplexitätsausbau](complexity-expansion-goal.md)
beschreibt integrierte Aufgaben für Token und Baby-1 sowie die Kriterien
für die nächsten Stufen.

Das nächste Ziel ist ein nutzbares integriertes Modell pro Strang.
Als Startwerte für den Entwicklungsaufwand gelten 50 % für Token,
35 % für Sensory und 15 % für Math. Der Maßstab für die Verteilung
sind die beobachteten Engpässe.

| Strang | Nächster Meilenstein | Erfolgsnachweis |
| --- | --- | --- |
| Token | Ein Modell mit 100.000 bis 1 Mio. Parametern auf echten Texten trainieren und als Inferenzmodell exportieren | Freie Generierung auf zurückgehaltenen Prompts, Validierungs- und Testverlust, Vergleich mit einem kleinen Transformer |
| Sensory | Ein dauerhaft laufendes Modell im vollständigen Debian-Desktop mit echten Anwendungen integrieren | Über sichtbare Quellen erworbene Fähigkeiten werden in neuen Aufgaben wiederverwendet und übertreffen eingefrorene Modelle und eine Zufallsreferenz |
| Math | Konkrete Engpässe aus den integrierten Läufen bearbeiten | Eine Abschätzung oder ein Beweis reduziert Kandidaten oder klärt eine beobachtete Fehlerursache |

Token verwendet den vorhandenen Tokenizer, Cross-Entropy, AdamW und
Sequenz-BPTT. Die Qualitätsprüfung folgt auf den ersten durchgängigen
Lauf. Skalierung auf 10 bis 100 Mio. Parameter folgt nach
Qualitätsvergleich und gezielter Verbesserung. Sensory entwickelt
die vorhandene VM- und Ereignisruntime mit lokalen Lernregeln weiter.
Der Debian-Desktop ist der primäre Lernpfad. Baby-1 dient der
kontrollierten Diagnose. Die frühe Desktop-Auswertung misst spontane
Handlungen, wahrnehmbare Folgen und Veränderungen durch Erfahrung.
Die Wiederverwendung in neuen Aufgaben bleibt der langfristige
Meilenstein. [Debian-Desktop-Forschungsplan](https://github.com/SirGator/NERVA_Modell/blob/0969c2e/research/SENSORY_DESKTOP_RESEARCH.md)
Die nachfolgende Framework-Roadmap bleibt als Bestand und
Arbeitsvorrat erhalten. Größere Erweiterungen werden von konkreten
Anforderungen der integrierten Modelle ausgelöst. Stabilitätsprüfungen
und Kontrollläufe bleiben Teil des Entwicklungsprozesses.

| Paket | Liefergegenstand | Stand |
| --- | --- | --- |
| 1 | Mechanismenkatalog, Fähigkeits- und Kompatibilitätsmatrix | [Bestandsaufnahme](framework-2-inventory.md) |
| 2 | Verträge, Registrierung, typisierte Ports und Zustandsverwaltung | Typisierter Rust-Vertrag und erste Adapter geprüft, planübergreifende Verträge offen |
| 3 | Deklarative Grammatik, Komposition und validierte Ausführungspläne | Grammatik, Austauschformat und heterogene Portprüfung umgesetzt, gleichzeitige Ausführung offen |
| 4 | Zell-, Synapsen-, Routing- und Topologievarianten | Bestehende Varianten erfasst |
| 5 | Austauschbare Gedächtnisfamilien | Mehrskaliger State-Space-Speicher, gemeinsames KV-Fenster und lineares assoziatives Gedächtnis implementiert |
| 6 | Attention, Selektion, Kompression, Rekonstruktion und Fusion | Differenzierbare Fusion, Blockkompression, Top-k-Selektion und typisierter Fenster-Attention-Readout |
| 7 | Kombinierbare Lern-, Entwicklungs- und Phasenregeln | Registrierte Pullbacks und benannte Parameter für SGD und AdamW über zusammengesetzte Pläne |
| 8 | Kompositionsalgebra, Kompatibilität, Stabilität, Terminierung, Gradientenfluss, Informationsverlust und Kosten in Lean | Vorhandene Beweisfamilien erfasst |
| 9 | Wirkungen, Nebenwirkungen, Wechselwirkungen und Trade-offs | Bestehende Versuche als Referenz |
| 10 | Reproduzierbare Generierung, Ablationen und Pareto-Optimierung | Deterministische Plansuche und Pareto-Auswahl implementiert |
| 11 | CPU-, CUDA-, Sparse-, Dense- und Tensor-Ausführung | Erst ausgewählte validierte Architekturen optimieren |
| 12 | Archive, Quantisierung, Export, Diagnostik und Skalierung | Versionierter Checkpoint für deklaratives Plantraining umgesetzt |

Die Kompositionsgrundlagen kommen vor neuen Mechanismenfamilien. Sie
müssen sequenzielle, parallele, bedingte, hierarchische und verschachtelte
Pläne sowie explizit begrenzte Rekurrenz ausdrücken. Token-Inferenz
friert Parameter und Topologie ein. Kontextzustände bleiben isolierbar
und zurücksetzbar. Autonome Aktivität und unbeschränkte Iteration sind
für diesen Inferenzmodus ausgeschlossen.

Experimente vergleichen mehrere Seeds auf getrennten Trainings-,
Validierungs- und Testdaten. Parameter-, Daten- und Rechenbudgets
werden angegeben, ebenso Verlust, Generalisierung, Speicher und
Informationsverlust, Trainings- und Inferenzaufwand, Durchsatz,
Latenz, Stabilität und Skalierbarkeit. Ergebnisse unterscheiden
Beweise, numerische Prüfungen und offene Hypothesen.

Neue Funktionen benötigen Unit-, Integrations-, Kompositions- und
Regressionstests. Differenzierbare Mechanismen erhalten numerische
Gradientenvergleiche. Diskrete Übergänge und Näherungen werden
dokumentiert. Je Paket werden die einschlägigen Rust-Tests, Clippy,
Lean-Builds und CPU-/GPU-Messungen ausgeführt und die Ergebnisse hier
oder im zugehörigen Paketdokument festgehalten.

## Paket 2 – erster typisierter Vertrag

`framework::mechanism::Mechanism` typisiert Eingabe, Ausgabe, Zustand
und Fehler. Eine Instanz hält den Zustand eines einzelnen Aufrufswegs
und veröffentlicht den Folgezustand erst bei erfolgreicher Transition.
Mehrere Instanzen können dieselbe Konfiguration nutzen. Der Reset
initialisiert die jeweilige Instanz neu. Die Registrierung verhindert
Namenskollisionen und bietet eine deterministische Reihenfolge.

Der Token-Inferenzmodus prüft deklarierte Parameter- und
Topologieschreibzugriffe sowie autonome Aktivität. Diese Prüfung setzt
korrekte Deklarationen der Implementierungen voraus. Zeitgrenzen und
typisierte Verbindungen zwischen verschiedenen Signaturen gehören zur
Ausführungsplanung aus Paket 3. Die freie Komposition ist noch offen.

Der erste Adapter verwendet die vorhandenen RMSNorm- und LayerNorm-Kerne.
Ein Integrationstest verkettet beide Adapter und vergleicht ihre
Ausgaben mit den direkten Tensoraufrufen. Weitere Tests prüfen
Instanzisolation, Reset, Fehlerzustand und Registrierungsgrenzen.

## Paket 3 – Sequenz, begrenzte Rekurrenz, Verzweigung und Fork/Join

`PlanSpec` beschreibt Aufrufe, Sequenzen und verschachtelte
Wiederholungen. Der Compiler löst registrierte Namen auf, prüft die
deklarierten Effekte und berechnet die maximale Aufrufzahl mit
Überlaufprüfung. Die deklarative Schnittstelle verbindet derzeit
Mechanismen, deren Ausgabe als Eingabetyp derselben Signatur nutzbar ist.
Die Wiederholung reicht die jeweils letzte Ausgabe weiter und hat eine
feste positive Grenze. Ein leerer Plan wirkt als Identität.

Eine Sitzung hält pro registriertem Namen einen Zustand. Dieselbe
Kennung teilt ihren Zustand über mehrere Aufrufe innerhalb der Sitzung.
Separate Sitzungen bleiben isoliert. Scheitert ein späterer Aufruf,
verwirft die Sitzung die vorgemerkten Zustände des gesamten Laufs.
Externe Effekte unterliegen weiterhin dem Vertrag des Mechanismus.
Der Integrationstest verwendet RMSNorm und LayerNorm aus dem Bestand
und prüft zusätzlich Wiederholung, Reset und Rollback.

Ein bedingter Knoten entscheidet über ein registriertes Prädikat auf dem
aktuellen Eingang. Der Compiler validiert beide Zweige. Die Obergrenze
umfasst die Entscheidung und das Maximum der beiden Zweigbudgets. Nur
der gewählte Zweig wird ausgeführt und kann seinen Zustand fortschreiben.
Prädikate sind laut Vertrag zustandsfrei und schreibgeschützt. Tests
prüfen die Validierung, das Budget, die getrennten Zweigzustände und
die Weitergabe von Prädikatfehlern.

Ein Fork/Join-Knoten führt alle Zweige mit demselben Eingang aus und
übergibt die Ergebnisse in Deklarationsreihenfolge an eine registrierte
typisierte Zusammenführung. Das Aufrufbudget addiert die Zweigbudgets
und zählt die Zusammenführung als einen Aufruf. Der Compiler lehnt
gemeinsam genutzte Zustandsplätze zwischen Zweigen ab, auch wenn sie in
einer Wiederholung oder bedingten Verzweigung verborgen sind. Scheitert
ein Zweig oder die Zusammenführung, verwirft die Sitzung alle
vorgemerkten Zustände.

Die erste Ausführung verarbeitet Zweige deterministisch auf einem Thread.
Eingaben für weitere Zweige werden über `Clone` bereitgestellt. Gleichzeitig
ausgeführte Zweige bleiben offen.

Mit dem Feature `checkpoint` kann `PlanDocument` als versionierte
Serde-Spezifikation gespeichert und geladen werden. Die JSON-Form
verwendet `version: "1"` und `plan` auf Dokumentebene sowie
`op` und `args` je Knoten. Beispielsweise beschreibt

```json
{"version":"1","plan":{"op":"call","args":"normalize"}}
```

einen Aufruf des lokal registrierten Mechanismus `normalize`. Version 1
kennt `call`, `sequence`, `repeat`, `branch` und `parallel`.
Die Datei enthält Struktur und registrierte Namen. Der Aufrufer
liefert Implementierungen, Ausführungsmodus und Budget beim Kompilieren.
Sitzungszustände und trainierte Parameter gehören zum Modell-Checkpoint.
Deserialisierung prüft die Dateistruktur, der Plancompiler prüft
Namensauflösung, Effekte, Verschachtelung und Aufrufbudget.

`PortRegistry` verbindet Mechanismen mit verschiedenen Rust-Ein- und
Ausgabetypen im selben Plan. Der Compiler prüft Sequenzkanten,
Prädikate, beide Ausgänge bedingter Knoten, Rückkopplung bei
Mehrfachwiederholungen, geordnete Eingänge binärer Joins und den
äußeren Ausgabetyp. Registrierung kann auch einen besitzenden
Eingangsträger wie `Vec<f32>` für einen Mechanismus mit geliehener
Slice-Eingabe wählen. Der bestehende Planexecutor übernimmt weiterhin
Effektprüfung, Aufrufbudget, Zustandsisolation und Rollback.

Die heterogene CPU-Referenz verwendet gemeinsam besessene Portwerte
über `Rc`, wodurch Forks den Portwert ohne Kopie seiner Nutzdaten
weiterreichen. Mechanismen erhalten geliehene Eingaben und verwenden
einen gemeinsamen Fehlertyp pro Registry. Die Implementierung prüft
Rust-Typidentität. Laufzeitabhängige Formen oder Tensor-Layouts
bleiben Voraussetzungen der jeweiligen Mechanismen.

## Paket 5 – diagonaler mehrskaliger State-Space-Speicher

`MultiScaleMemory` verwendet pro Kanal und Retention einen Zustand.
Der Übergang ist `s' = r*s + (1-r)*x`. Ein Plan kann ihn unter
demselben Mechanismenvertrag wie andere Zustandsübergänge einsetzen.
In Token-Inferenz ändern sich ausschließlich Sitzungszustände.
Reset stellt den Nullzustand her. Die Ausgabe hält eine unveränderliche
Referenz auf den aktualisierten Zustand in der Reihenfolge
Retentionsskala, Kanal.

Bei Eingabebreite `d` und `k` Retentionen benötigt der Filter pro Schritt
`k*d` Zustandswerte und entsprechend viele skalare Aktualisierungen.
Der Zustand wächst unabhängig von der Länge der Eingabefolge.
Er verdichtet den Verlauf zu gewichteten Summen. Einzelne frühere
Einträge sind im Allgemeinen nicht rekonstruierbar. Der Filter ist
damit ein Kandidat für verzögerungsarme Kontextzusammenfassungen.
Vergleichende Gedächtnis- und Sprachmodellmessungen stehen aus.

Numerische Differenzen prüfen die lokalen Ableitungen nach Eingang,
Vorzustand und Retention. Die Retention ist in der Inferenz feste Konfiguration.
Ihr Training über aufgezeichnete Folgen ist in Paket 7 beschrieben.

### Begrenztes Key-Value-Fenster

`KeyValueWindow` hält die jüngsten Key- und Value-Zeilen in zwei
Ringpuffern. Der Positionsabruf liefert die exakten gespeicherten
Werte; nach dem Verdrängen der ältesten Zeile ist deren Abruf nicht
mehr möglich. Chronologisch geordnete Pufferausschnitte erlauben
Attention ohne Umkopieren der Zeilen. Der CPU-Pfad von NERVA Token
verwendet dieses gemeinsame Fenster. CUDA verwendet sein
gerätebezogenes Fenster.

Der direkte CPU-Pfad schreibt pro Schritt nur eine Zeile. Der
`WindowMemory`-Adapter für Architekturpläne erzeugt für Rollback
pro Schritt einen Schnappschuss. Seine Kopierkosten sind proportional
zum aktuellen Fensterinhalt. Das Ablaufen alter Zeilen und die
Positionswahl sind diskret; der Adapter implementiert keine
Ableitungen. Tests vergleichen das Ringfenster mit einer
chronologischen Referenz und prüfen Zusammensetzung, Reset sowie
Rollback. Vergleichende Sprachmodellmessungen mit dem
State-Space-Speicher stehen aus.

Der bestehende `attention_profile` lief in Release auf CPU und RTX 3060
mit Breite 24, Fenster 72 und sieben Stichproben je Sequenzlänge.
Für 2.048 Zeilen meldete er für die gebündelte Sliding-Attention
3,149 ms auf CPU und 1,069 ms auf CUDA. Diese Messung erfasst
Forward und Backward der Attention-Kerne. Die Kopierkosten der
transaktionalen Fensterzustände erfordern eine eigene Messung.

### Lineares assoziatives Gedächtnis

`LinearAssociativeMemory` verwendet eine Zustandsmatrix mit
`d_key * d_value` Werten. Beim Schreiben wendet es die Retention auf
die Matrix an und addiert das äußere Produkt von Wert und Schlüssel.
Der anschließende Abruf multipliziert die Matrix mit der Anfrage.
Reine Abfragen lassen den Zustand unverändert. Schlüssel, Werte und
Anfragen stammen vom Aufrufer. Beispielsweise können normalisierte
Schlüssel durch einen vorgeschalteten Mechanismus erzeugt werden.

Die Speichergröße wächst unabhängig von der Anzahl der Schreibvorgänge.
Lesen und Schreiben kosten jeweils proportional zur Matrixgröße.
Im reellen Modell trägt jede neue Assoziation entsprechend dem
Skalarprodukt von Schlüssel und Anfrage zum Ergebnis bei. Lean
formalisiert diesen Zusammenhang und den verschwindenden Beitrag
orthogonaler Schlüssel. Ähnliche Schlüssel können sich überlagern.
Auch bei orthogonalen Schlüsseln werden ältere Einträge durch
Schreibvorgänge mit Retention unter eins abgeschwächt.

Der CPU-Pfad verwendet einen privaten Sitzungszustand. Numerische
Tests prüfen die lokalen Ableitungen nach Vorzustand, Retention,
Schlüssel, Wert und Anfrage. Die Entscheidung, ob geschrieben wird,
ist diskret. Planweites Gradiententraining, GPU-Kerne und gepaarte
Abrufvergleiche mit anderen Speichern bleiben offen.

## Pakete 9 und 10 – gepaarter verzögerter Bitabruf

Der [reproduzierbare Abrufversuch](experiments/memory-recall.md)
vergleicht KV-Fenster und State-Space-Speicher mit identischem
Nutzdatenbudget, fünf Seeds, getrennten Datensplits und gleichen
Decoderbudgets. Rohdaten dokumentieren die Unterschiede innerhalb
und außerhalb des Fensters. Sprachmodellvergleiche sind in den folgenden Abschnitten dokumentiert.

## Paket 7 – Reverse-Mode für Speicherübergänge

`DifferentiableMechanism` nimmt getrennte Rückwärtssignale für
Ausgabe und Folgezustand entgegen. Der mehrskalige und der lineare
assoziative Speicher liefern Gradienten für ihre Eingaben, den
Vorzustand und die jeweils verwendete Retention. Ein Rückwärtsaufruf
ändert den Vorwärtszustand nicht. Der assoziative Speicher berechnet
den benötigten Folgezustand erneut. Ein reiner Abruf hat keinen
Schreibgradienten. Die Schreibentscheidung bleibt für die Ableitung
fest. Beide Implementierungen differenzieren das reelle Modell und
verwenden Fließkommaarithmetik zur numerischen Auswertung.

Tests reichen Zustandsgradienten über mehrere Schritte zurück und
vergleichen Eingabe- und gemeinsam genutzte Retentionsgradienten
mit zentrierten Differenzen über die gesamte Folge.

`RecurrentTape` begrenzt die Länge einer Folge vor der Ausführung und
zeichnet die Übergänge einer Mechanismusinstanz auf. Sein Rückwärtslauf
verwendet Ausgangsgradienten und einen optional durch Null belegten
Endzustandsgradienten. Er liefert die Gradienten chronologisch, damit
der Aufrufer Beiträge gemeinsam genutzter Parameter zusammenführen
kann. Ein Anfangszustand kann aus einem früheren Segment stammen.
Ein Test prüft die Segmentierung mit übergebenem Grenzgradienten
gegen den durchgehenden Lauf. Lean formalisiert dieselbe Eigenschaft
für das reelle Modell des diagonalen Speichers.

Der vorhandene `Sgd` summiert die Beiträge zu gemeinsam genutzten
Retentionen über das Tape. Er prüft Werte und Form und projiziert
Aktualisierungen auf das zulässige Intervall `[0, 1]`. Das Ergebnis
ist eine neue Konfiguration für einen folgenden Lauf. Eine laufende
Inferenzsitzung kann ihre Parameter nicht über den Mechanismus ändern.
Ein synthetischer Lerntest prüft, dass der Fehler eines verzögerten
Zielwerts sinkt. Weitere Tests prüfen beide Projektionsgrenzen und den
Umgang mit ungültigen Gradienten.

`run_recorded` protokolliert den Vorwärtslauf eines deklarativen
Plans über denselben Executor. Das Protokoll enthält Eingabequellen,
ausgewählte Zweige, registrierte Aufrufe mit Vorgängerzuständen und
die geordneten Eingaben jedes Joins. Wiederholte Aufrufe desselben
Zustandsplatzes sind verknüpft. Die erste Verwendung eines Platzes
verweist auf den Sitzungszustand am Beginn dieses Laufs.
Ein fehlgeschlagener Lauf liefert kein Protokoll und veröffentlicht
keinen der vorgemerkten Zustände.

Für heterogene Pläne bleiben die konkreten Rust-Typen über
geprüfte Downcasts zugänglich. Die Aufzeichnung ist optional.
Sie klont Werte und Zustände des homogenen Plans, während die
heterogene Referenz ihre unveränderlichen Snapshots über `Rc`
teilt. Der Plancompiler begrenzt die Anzahl der Ereignisse bereits
über das Aufrufbudget. `PlanTrace::backward` führt Rückwärtssignale
über diese Abhängigkeiten. An Forks addiert es die Beiträge zur selben
Eingabe. Für einen wiederverwendeten Zustandsplatz reicht es das
Zustandssignal an den jeweils früheren ausgeführten Aufruf weiter.
Die Aufzeichnung legt den bedingten Pfad fest. Anwender stellen die
lokalen Ableitungen von Aufrufen und Joins sowie die Addition
typisierter Gradienten bereit. Ihre Parameterwerte müssen zum
aufgezeichneten Vorwärtslauf passen.

Ein Test vergleicht Eingabe- und Gewichtsgradienten eines Plans mit
Verzweigung, wiederverwendetem Zustand und Join mit numerischen
Differenzen. Ein zweiter Test verwendet die bestehende Ableitung
des mehrskaligen Speichers für zwei verkettete heterogene Ports.
Der Rückwärtslauf liefert Parameterbeiträge pro Aufruf mit
registriertem Namen.

`PortRegistry::register_with_pullback` bindet eine lokale Ableitung
an dieselbe Mechanismusinstanz wie den Vorwärtsaufruf.
`register_join_with_pullback` bindet die Ableitung eines binären Joins.
`run_for_backward` hält die zum Lauf gehörende Registry fest und
verwendet deren Ableitungen beim Rückwärtslauf. Fehlende Ableitungen
werden beim Rückwärtslauf gemeldet, wenn ein Gradient den betreffenden
Aufruf erreicht. `PortGradient` definiert die Addition am
gemeinsam genutzten Port. Die Referenz für `Vec<f32>` prüft Typ,
Länge und endliche Summen.
`PlanParameters` verwaltet skalare Werte mit Grenzen, adressiert über
Mechanismusname und lokalen Parameternamen. Registrierte Ableitungen
können ihre Parameterbeiträge als `NamedGradients` ausgeben. Der
vorhandene SGD-Optimierer summiert diese Beiträge über ausgeführte
Aufrufe und aufgezeichnete Läufe eines Batches, bevor er je Parameter
ein projiziertes Update berechnet. Parameter ohne Beitrag behalten
ihren Wert. Jede Aktualisierung prüft den aufgezeichneten Wert des
betroffenen Parameters gegen die Tabelle. Die neue Tabelle wird nur
bei vollständigem Erfolg zurückgegeben und kann beim Aufbau des
nächsten Plans verwendet werden.

Der Integrationstest verwendet einen Plan mit wiederholtem Aufruf
eines trainierbaren Mechanismus und einem zweiten Mechanismus mit
eigenem Gewicht. Er prüft das gemeinsame Update über zwei Läufe,
die untere Projektionsgrenze und veraltete Einzelbeiträge.
`PlanAdamW` nutzt dieselbe skalare AdamW-Aktualisierung wie der
Graphoptimierer. Momente und Update-Zähler gehören zur Kombination
aus Mechanismusname und Parametername. Inaktive Parameter behalten
ihren Wert und ihre Historie. Ein externer Austausch des Werts
beginnt beim nächsten Update mit neuen Momenten. Ungültige Gradienten
oder numerisch überlaufende Momente lassen sowohl die eingereichte
Parametertabelle als auch die Optimiererhistorie unverändert.

`PlanFactories` baut aus Architektur und Parametertabelle eine
neue Registry. Dabei wird jede referenzierte Mechanismuskennung
einmal instanziiert, auch wenn sie in Wiederholungen oder mehreren
alternativen Zweigen erscheint. Einrichtungsfunktionen ergänzen
Prädikate, Joins und feste Mechanismen. Die erzeugte Registry besitzt
ihre Konfiguration und kann neben älteren Sitzungen bestehen.
Vor der Ausführung prüft der Plancompiler weiterhin Ports, Effekte
und Aufrufbudget. Integrationstests verwenden denselben Fabriksatz
für den normalen Trainingslauf und für einen geladenen Checkpoint.

`PlanParameters::bind` verknüpft einen lokalen Parameternamen mit
einer vorhandenen kanonischen Identität. Die Fabriken lesen darüber
denselben Wert. SGD und AdamW summieren die Beiträge aller Bindungen
unter dieser Identität und aktualisieren sie gemeinsam. Die
Mechanismen besitzen weiterhin ihre jeweils eigenen Sitzungszustände.
Grenzen und Optimiererhistorie liegen am kanonischen Parameter.

## Paket 12 – Checkpoint für deklaratives Plantraining

`PlanTrainingCheckpoint` hält die versionierte Architekturspezifikation,
die Zahl abgeschlossener Batches, benannte Parameter samt Grenzen
und optional AdamW-Hyperparameter, Momente und Update-Zähler fest.
Mit `checkpoint` kann der Schnappschuss über Serde als JSON gespeichert
werden. Beim Wiederherstellen werden Parameterwerte, eindeutige
Identitäten, Hyperparameter und Momentwerte geprüft. Optimiererhistorie
für einen zwischenzeitlich ersetzten Parameterwert wird beim Speichern
ausgelassen. Der Wiederaufnahmetest vergleicht Parameter und
Optimiererzustand nach dem nächsten Batch exakt mit dem durchgehenden
Lauf. Checkpoints mit Parameterbindungen verwenden Version 2 und
speichern jede Bindung mit ihrem kanonischen Ziel. Version 1 bleibt
für Tabellen ohne Bindungen les- und schreibbar. Ein Test prüft die
Wiederaufnahme mit einem gemeinsam genutzten Parameter und genau
einem AdamW-Historieneintrag.

Der Checkpoint beschreibt eine Batchgrenze. Mechanismusimplementierungen,
Ausführungsbudget, Datencursor, Zufallszustand außerhalb des Plans und
lebende Sitzungsaktivierungen werden vom aufrufenden Training bereitgestellt.

## Pakete 5 und 9 – mehrskaliger Kontext in NERVA Token

NERVA Token verwendet `MultiScaleMemory` in einer kausalen
Inferenzsitzung für Auswertung und Greedy-Generierung. Das
[gepaarte Experiment mit fünf Seeds](https://github.com/SirGator/Nerva-Token/blob/main/docs/benchmarks/multiscale-readout.md)
verwendet denselben eingefrorenen Backbone und Vokabular-Kopf je Seed.
Auf dem kleinen Testsplit stieg der Verlust mit den fest
konfigurierten Skalen von 2,0321 auf 2,0766.

Ein zweiter Lauf trainierte Vokabular-Kopf und Retentionen gemeinsam
mit dem rekurrenten Framework-Tape bei eingefrorenem Backbone.
Nach derselben Zahl zusätzlicher Head-Updates lag der Testverlust
bei 1,7818 für den Standard-Readout und 1,8339 für den mehrskaligen
Readout.

Beim gemeinsamen Training mit dem kontinuierlichen Backbone
führt NERVA Token die Eingabegradienten des Speichers ins vorhandene
Sequenz-BPTT zurück. Im gepaarten Vergleich sank der mittlere
Testverlust von 0,6163 auf 0,6025. Vier der fünf Seeds verbesserten
sich.

Der [Delayed-Copy-Vergleich](https://github.com/SirGator/Nerva-Token/blob/main/docs/benchmarks/multiscale-delayed-copy.md)
trainiert nur auf dem Kopiersuffix und hält die früheren Zustände
für das Rückwärtssignal fest. Über zusätzliche Verzögerungen von
0, 16 und 64 Positionen blieb die Testgenauigkeit beider Varianten
unter der Referenz von 33,3 Prozent für Raten aus drei Symbolen.
Das Ergebnis auf kurzen Sätzen überträgt sich damit in diesem
Versuch nicht auf zuverlässigen verzögerten Abruf.
Größere Trainingsbudgets, weitere Speicherfamilien und
Skalierungsmessungen bleiben offen.

### Deklarative Architektursuche

`ArchitectureSpace` erzeugt bis zur angegebenen Kandidatengrenze
deterministisch alle Kombinationen benannter Alternativen. Dieselbe
Wahl gilt für alle Aufrufe einer Kennung im Ausgangsplan.
Leere Sequenzen ermöglichen eine Ablation. Kandidaten werden über
den vorhandenen Plancompiler validiert. `pareto_frontier` minimiert
Validierungsverlust und ganzzahlige Ressourcenwerte komponentenweise.
Gleichwertige Kandidaten bleiben erhalten.

Das [Beispiel mit sechs Speicherplänen](experiments/memory-architecture-search.md)
wählt auf Validierungsdaten zwischen Fehler, Aufrufzahl und
Zustandsgröße. Die Testdaten werden erst danach ausgewertet.

Die erste [Suche über trainierte Token-Readouts](https://github.com/SirGator/Nerva-Token/blob/main/docs/benchmarks/multiscale-copy-search.md)
bewertet sechs Varianten auf Delayed Copy mit fünf Seeds. Die
Pareto-Front verwendet Validierungsverlust, Parameterzahl und
zusätzlichen Kontextzustand. Drei Kandidaten gelangen in die
Testauswertung. Die beste Trefferquote liegt bei 28,0 Prozent.
Weitere Mechanismusfamilien sind offen.

Das [CPU-Profil der sechs trainierten Readouts](https://github.com/SirGator/Nerva-Token/blob/main/docs/benchmarks/multiscale-copy-cpu.md)
erfasst Trainingszeit, Inferenzdurchsatz und Token-Latenzen.
Im ersten Release-Lauf erreichte der Standard-Readout rund
262.000 Tokens/s. Die Varianten mit Speicher lagen bei
255.000 bis 258.000 Tokens/s.

Im [gepaarten CPU- und CUDA-Profil](https://github.com/SirGator/Nerva-Token/blob/main/docs/benchmarks/multiscale-copy-cuda.md)
erreichte der kompakte CUDA-Backbone im seriellen Token-Pfad etwa
25.000 Tokens/s für dieses 32-Neuronen-Modell. Die größte gemessene
Logit-Abweichung betrug 0,000000715. Gepackte CUDA-Ausführung und
Gesamtspeicherbedarf bleiben für diesen Vergleich offen.

## Paket 6 – Residual- und Produktfusion

`ElementwiseFusion` stellt skalierte Residualaddition und
elementweise Multiplikation als typisierte binäre Joins bereit.
Die CPU-Implementierung prüft Zeilenlänge und endliche Werte.
Die registrierten Ableitungen liefern getrennte Signale für
beide Pfade. Treffen diese an einer gemeinsam genutzten Quelle
zusammen, summiert der bestehende Rückwärtslauf ihre Beiträge.

Tests vergleichen beide lokalen Ableitungen mit zentrierten
Differenzen und prüfen die Verkettung in einem Plan. Lean
formalisiert die exakte Störung der Residualaddition und den
bilinearen Restterm der Produktfusion im reellen Modell.
Die Residualskalierung ist feste Konfiguration. Weitere
Attention- und Selektionsmechanismen bleiben offen.

### Blockkompression und Rekonstruktion

`BlockMean` speichert pro Block einen Mittelwert und die Form der
ursprünglichen Zeile. `BlockReconstruct` wiederholt jeden Mittelwert
über die ursprünglichen Positionen. Ein kürzerer Endblock erhält
seine tatsächliche Länge. Der typisierte Plan verbindet beide
Operationen und führt die Gradienten durch Mittelung und
Wiederholung zurück. Die Blockbreite ist feste Konfiguration.

Bei Breite `d` und Blockgröße `b` werden `ceil(d/b)`
Werte gespeichert. Unterschiede innerhalb eines Blocks gehen
verloren. Lean zeigt diesen Informationsverlust anhand zweier
verschiedener reeller Eingaben mit gleichem Mittelwert. Rust-Tests
prüfen auch Endblöcke und den Gradienten der zusammengesetzten
Rekonstruktion. Auswertungen auf Sprachdaten und adaptive
Kompressionsmechanismen bleiben offen.

### Top-k-Selektion und sparse Rekonstruktion

`TopK` speichert bis zu `k` Werte mit den größten Beträgen und
ihren ursprünglichen Koordinaten. Bei gleichen Beträgen hat der
kleinere Index Vorrang. `ScatterSelected` rekonstruiert eine dichte
Zeile mit Nullen an verworfenen Stellen. Der Auswahlpfad benötigt
temporär einen Index pro Eingabewert.

Der lokale Rückwärtslauf hält die gewählte Indexmenge fest.
Wechselt die Auswahl an einer Betragsgleichheit, kann der Übergang
nicht differenzierbar sein. Tests prüfen die Regel für Gleichstände
und die Ableitung abseits dieser Grenze. Lean beweist den
paarweisen Austauschschritt für den quadratischen
Rekonstruktionsfehler. Ein Laufzeitvergleich mit dichter
Ausführung bleibt offen.

### Top-k-Attention

`Attention::forward_top_k` wählt pro Query bis zu `k` der
zulässigen Keys nach vorzeichenbehaftetem Logit samt relativem Bias
aus. Kausal- und Fenstermaske gelten vor der Auswahl. Softmax
normalisiert nur die ausgewählten Einträge. Bei gleichen Logits
hat der frühere Key Vorrang. Der gemeinsame Rückwärtslauf verwendet
die ursprünglichen Key-Positionen für Bias-Ableitungen und hält
die Auswahl für die lokale Ableitung fest.

Tests prüfen dichte Gleichheit bei vollständiger Auswahl, kausale
Gleichstände und Bias-Gradienten bei nicht zusammenhängenden Keys.
Der CPU-Pfad berechnet weiterhin die Scores aller sichtbaren Keys,
speichert aber nur ausgewählte Gewichte für Rückwärtslauf und
Wertsumme.

NERVA Token bindet dieselbe Auswahl in den kausalen KV-Ringpuffer
ein. Der streamingfähige CPU-Kern arbeitet über beide chronologischen
Segmente des Puffers. Die Tests vergleichen alle Teilungsstellen
mit der aufgezeichneten Attention sowie einen Token-Lauf über
mehrere Pufferumläufe. Bei vollständiger Auswahl bleibt der
dichte Pfad aktiv. Bei Top-1 wählt CUDA den besten Key direkt
im geräteseitigen Ringpuffer und liest dessen Value. Bei Gleichstand
gewinnt der älteste sichtbare Key. Tests prüfen CPU-Parität bei
wachsenden und umlaufenden Puffern sowie die resultierenden Token-Logits.
Der CUDA-Ringpuffer unterstützt außerdem aktive Top-k-Auswahlen bis
32 Keys. Er berechnet die Scores einmal, wählt pro Runde den besten
verbleibenden Key und wendet Softmax nur auf die ausgewählten Scores
an. Die Wertsumme folgt der chronologischen Reihenfolge. Eine
vollständige Auswahl nutzt den dichten Pfad, aktive Auswahlen über
32 Keys laufen in NERVA Token auf der CPU.

`train_batch_with_top_k_attention_on_suffix` verbindet die
aufgezeichnete Top-k-Attention mit dem vorhandenen Sequenz-BPTT
von NERVA Token. Bei aktiver Auswahl wird Attention auf der CPU
differenziert. Präfix-Keys können zu späteren Zielpositionen
beitragen. Die Tests bestätigen gleiche Verluste zwischen
Streaming und Training vor dem Update und exakte Übereinstimmung
mit dem dichten Training bei vollständiger Auswahl.
Ein [gepaarter Delayed-Copy-Vergleich](https://github.com/SirGator/Nerva-Token/blob/main/docs/benchmarks/top-k-delayed-copy.md)
mit fünf Seeds und gemeinsamem Positionshinweis wählte Top-1 bei
beiden Verzögerungen anhand der Validierungsdaten. Top-1 erreichte
39,0 Prozent Testgenauigkeit. Dichte Attention erreichte rund
28 Prozent. In der [Ablation ohne Positionshinweis](https://github.com/SirGator/Nerva-Token/blob/main/docs/benchmarks/top-k-delayed-copy-no-prior.md)
sank Top-1 bei beiden Verzögerungen auf 27,3 Prozent. Keine Variante
erreichte die Zufallsreferenz von 33,3 Prozent.

Das [CPU-Kernprofil](experiments/top-k-attention-cpu.md) vergleicht
Streaming und gebündelte Vorwärts- und Rückwärtsläufe. Bei Fenster
512 benötigte Top-1 1,727 ms für einen kombinierten Lauf gegenüber
5,505 ms für dichte Attention. Beim Streaming mit Fenster 32
und Top-16 war die Auswahl langsamer.

Auf einer GeForce RTX 3060 maß das Beispiel `attention_profile` im
Modus `cuda-top-one` die folgenden Mediane aus sieben gepaarten
Durchläufen. Jeder Durchlauf umfasst 256 Abfragen mit Breite 24
einschließlich Query-Upload und Ergebnis-Download. Der KV-Ring ist
bereits befüllt. Token-Backbone und KV-Schreibkosten liegen außerhalb
der Messung.

| Fenster | Dichte Attention (ms) | Top-1 (ms) |
| ---: | ---: | ---: |
| 32 | 4,266 | 4,247 |
| 128 | 7,640 | 4,605 |
| 512 | 17,260 | 4,667 |

```bash
cargo run --locked --release --features tensor,cuda --example attention_profile -- cuda-top-one
```

Mit demselben Messaufbau ergab die größere Auswahl folgende Werte.
Die dichte Referenz wurde für jedes k neu gemessen.

| Fenster | Dicht für Top-4 (ms) | Top-4 (ms) | Dicht für Top-16 (ms) | Top-16 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 4,228 | 4,825 | 4,228 | 10,854 |
| 128 | 7,648 | 6,654 | 6,598 | 12,945 |
| 512 | 15,074 | 6,597 | 14,990 | 17,087 |

Für Top-4 amortisierte sich die Auswahl ab Fenster 128. Für Top-16
überwog in allen drei Messungen der Aufwand der wiederholten
Auswahlrunden. Die Messung trifft keine Aussage über CUDA-Training
oder die Laufzeit des gesamten Sprachmodells.

```bash
cargo run --locked --release --features tensor,cuda --example attention_profile -- cuda-top-k 24 4
cargo run --locked --release --features tensor,cuda --example attention_profile -- cuda-top-k 24 16
```

Für 8 bis 32 ausgewählte Keys und bis zu 512 sichtbare Keys
verwendet CUDA jetzt ein bitonisches Sortiernetz im Shared Memory.
Die Auswahl berücksichtigt weiterhin die chronologische Reihenfolge
bei Gleichstand und bei der Wertsumme. Kleinere Auswahlen und
längere Fenster behalten ihren bisherigen Auswahlkern.

Die erneute Top-16-Messung mit demselben Aufruf ergab folgende
Mediane. Bei Fenster 32 blieb dichte Attention schneller. Bei 128
und 512 war die sortierte Auswahl im gemessenen Aufbau schneller.

| Fenster | Dichte Referenz (ms) | Top-16 mit Sortiernetz (ms) |
| ---: | ---: | ---: |
| 32 | 4,251 | 4,599 |
| 128 | 7,664 | 6,681 |
| 512 | 14,994 | 8,743 |

CPU/CUDA-Tests prüfen Gleichstände, Pufferumläufe sowie Fenster
auf beiden Seiten der 512-Key-Grenze.

[Lean-Nachweis zur Top-k-Auswahl](https://github.com/SirGator/NERVA_Math/blob/11b750b/Token/Stability/SparseAttention.lean)
beweist für reelle Scores die Eindeutigkeit der ausgewählten Menge
bei striktem Randabstand. Bei gleichmäßigem Scorefehler bleibt die
Auswahl stabil, wenn der Abstand zwischen jedem ausgewählten und
jedem ausgelassenen Key größer als der doppelte Fehler ist.
Ein Gleichstand am Rand erlaubt Rangwechsel durch beliebig kleine
Störungen. Bei unterschiedlichen Values kann das die Ausgabe abrupt
ändern. Das reale Modell liefert keine gerätespezifische
Gleitkommafehlerschranke.

Der Rust-Rückwärtslauf hält die ausgewählte Menge fest. Zentrale
Differenzen prüfen Query-, Key-, Value- und Bias-Gradienten in einem
Fall mit striktem Randabstand. An Rangwechseln wird keine Ableitung
der diskreten Auswahl verwendet.

[Lean-Nachweis zum Kürzungsfehler](https://github.com/SirGator/NERVA_Math/blob/99d6fc7/Token/Stability/SparseAttention.lean)
zerlegt dichte Attention in die gewichteten Readouts der behaltenen
und der verworfenen Keys. Der absolute Fehler pro Value-Koordinate
ist höchstens die verworfene dichte Softmax-Masse multipliziert mit
der Spannweite dieser Koordinate über den sichtbaren Keys.

`Attention::top_k_discarded_mass` misst diese Masse pro Query auf
einer dicht aufgezeichneten CPU-Referenz und berücksichtigt das
jeweils sichtbare Fenster. Ein Regressionstest erreicht die
Schranke mit konstanten, entgegengesetzten Values auf den beiden
Teilmengen und prüft den Spezialfall vollständiger Auswahl.
Die Schranke gilt für den Attention-Readout bei gleichen Scores
und Values. Ihre Aussage endet vor nachgelagerten Modellschichten.

Die [Fensterstudie zum Kürzungsfehler](experiments/top-k-attention-error.md)
misst dieselbe Diagnose über fünf Seeds, drei Fenstergrößen und
vier Auswahlbudgets. Bei Fenster 512 verwirft Top-16 im Mittel
93,78 Prozent der dichten Masse ohne Distanzbias und 13,03 Prozent
mit Distanzbias. Die Studie enthält Rohdaten und einen separaten
Vergleich der größten beobachteten Fehler.

Die CPU-Attention unterstützt mit `MassAttention` eine variable
Auswahlgröße pro Query. `DiscardedMassBudget` begrenzt die
verworfene dichte Softmax-Masse auf einen Anteil zwischen 0 und 1.
Nach dem Ranking werden die schwächsten Keys entfernt, solange
ihre gemeinsame Masse im Budget liegt und mindestens ein Key
übrig bleibt. Bei gleichen Scores bleiben frühere Keys zuerst
erhalten. Budget 0 verwendet dichte Attention. Budget 1
entspricht Top-1.

Die Variante nutzt die vorhandene Rückwärtsrechnung mit
festgehaltener Auswahl und unterstützt kausales Streaming über
beide Segmente des CPU-Ringpuffers. Tests prüfen das kleinste
zulässige Auswahlbudget, feste Top-k-Referenzen, Gleichstände und
die Gradientenparität. Die Auswahl wertet alle sichtbaren Scores
aus und sortiert sie.

[NERVA Token](https://github.com/SirGator/Nerva-Token/commit/836d3a5)
verwendet dasselbe Budget in `mass_attention_session` und
`greedy_with_mass_attention`. Der KV-Ring ist sitzungslokal und der
Backbone-Zustand wird beim Start zurückgesetzt. Der Integrationstest
vergleicht den Readout mit dem Framework-Tape über Ringpufferumläufe
und prüft wiederholte Generierung mit unveränderter Topologie.
[Das Token-Suffixtraining](https://github.com/SirGator/Nerva-Token/commit/e12c000)
verwendet das variable Budget ebenfalls. Die Auswahl wird für jede
Abfrage im Vorwärtslauf festgelegt und im Rückwärtslauf gehalten.
Präfix-Keys bleiben für spätere beaufsichtigte Abfragen sichtbar.
Tests prüfen den Verlust gegen die Streaming-Inferenz und die
Übereinstimmung mit dichtem CPU-Training bei Budget 0. Die
massenbasierte Attention im Training läuft auf der CPU.

Für die Inferenz unterstützt der CUDA-KV-Ring jetzt Massenbudgets
bei bis zu 512 sichtbaren Keys. Der Kern nutzt das vorhandene
Sortiernetz, ermittelt danach die größte verwerfbare Restmenge
und summiert die Werte der behaltenen Keys. CPU und CUDA können
Gleitkommawerte in unterschiedlicher Reihenfolge summieren. Die
Tests prüfen Readout-Parität unter Toleranz, Gleichstände und die
Fenstergrenze.

Die folgende Messung auf einer RTX 3060 umfasst je Durchlauf 256
Abfragen der Breite 24 auf einem bereits befüllten KV-Ring.
Die Tabelle zeigt Mediane aus sieben gepaarten Durchläufen.
Die dichte Referenz wurde für jedes Budget neu gemessen.

| Fenster | Dicht bei 0,1 (ms) | Budget 0,1 (ms) | Dicht bei 0,9 (ms) | Budget 0,9 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 4,245 | 6,205 | 4,241 | 6,261 |
| 128 | 7,355 | 10,846 | 7,680 | 10,831 |
| 512 | 14,989 | 23,006 | 14,990 | 23,283 |

In allen sechs Fällen lag die Latenz der massenbasierten Auswahl
über der dichten Referenz. Die Messung umfasst Query-Upload und
Ergebnis-Download. KV-Schreibkosten und Modelllaufzeit liegen
außerhalb der Messung.

```bash
cargo run --locked --release --features tensor,cuda --example attention_profile -- cuda-mass 24 0.1
cargo run --locked --release --features tensor,cuda --example attention_profile -- cuda-mass 24 0.9
```

Der [gepaarte Token-Vergleich](https://github.com/SirGator/Nerva-Token/blob/03b773c/docs/benchmarks/mass-delayed-copy.md)
prüft drei Massenbudgets, Top-1, Top-4 und dichte Attention über
fünf Seeds, zwei Verzögerungen und disjunkte Datensplits. Die
Pareto-Auswahl berücksichtigt jetzt die tatsächlich ausgewählten
Keys auf den Validierungsabfragen. Mit Positionshinweis bleibt
Top-1 bei beiden Verzögerungen allein auf der Front. Ohne Hinweis
liegt das Budget 0,70 nur bei der kürzeren Verzögerung auf der
Front. Dort hält es im Mittel 3,64 Keys. Alle Varianten bleiben
ohne Hinweis unter der Zufallsreferenz der Kopieraufgabe.

### Fenster-Attention in deklarativen Plänen

`WindowAttention` liest einen unveränderlichen Snapshot des
`WindowMemory` und verbindet ihn mit einem separaten Query-Port.
Dichte Attention, festes Top-k und das Massenbudget verwenden
dieselbe Ein- und Ausgabesignatur und können in einem Plan
ausgetauscht oder bedingt aufgerufen werden. Der Adapter nutzt
den bestehenden CPU-Kernel, prüft leere Caches und vergleicht
die Query-Breite mit der gespeicherten Key-Breite. Die Value-Breite
kommt aus dem Cache.

Ein Integrationstest kompiliert ein serialisierbares `PlanDocument`,
das Query und Cache über einen typisierten Join verbindet und
zwischen Top-1 und Massenbudget verzweigt. Der Test prüft auch
Ringpufferumläufe, getrennte Sitzungen, Reset und das Verwerfen
eines Cache-Updates nach einem nachgelagerten Fehler.

`WindowAttention::register`, `WindowMemory::register` und
`WindowAttentionInput::register_join` binden die lokalen
Rückwärtsregeln an dieselben typisierten Ports. Der Readout
rekonstruiert aus dem aufgezeichneten Cache die ursprüngliche
Auswahl und verwendet das Tensor-Backward mit festgehaltenen
Keys. Der Cache addiert den direkten Signalgradienten zum
Gradienten des Folgezustands. Der neueste Eintrag wird zum
Gradienten der aktuellen Schreiboperation, überlebende ältere
Einträge werden in chronologischer Reihenfolge an den
Vorzustand weitergegeben. Verdrängte Positionen tragen null bei.

Ein Test reicht Zustandsgradienten über vier aufgezeichnete
Planaufrufe zurück und vergleicht Key- und Value-Ableitungen
mit zentralen Differenzen. Der Test umfasst dichte Auswahl,
Top-1 und das Massenbudget. Die direkte Registrierung
verwendet einen festen Bias. Diese Ausführung speichert
Cache-Snapshots und rekonstruiert beim Rückwärtslauf ein
CPU-Tape. Der spezialisierte Token-Trainingspfad hat eigene
Speicher- und Laufzeiteigenschaften.

[Lean-Nachweis für das KV-Fenster](https://github.com/SirGator/NERVA_Math/blob/83c5cc7/Token/Memory/Window.lean)
beweist im reellen Modell die transponierte Cache-Operation
für wachsende und volle Fenster. Der Beweis deckt die Addition
von Readout- und Folgezustandssignal ab. Nach mindestens so
vielen vollen Schreiboperationen wie Fensterplätzen erreicht
ein rein terminales Cache-Signal keine Zeile des früheren
Fensters mehr. Readout-Signale vor der Verdrängung können
weiterhin zu diesen Zeilen beitragen. Der Rust-Test prüft den
terminalen Fall zusätzlich über zwei volle Schreiboperationen
bei Kapazität zwei.

`PlanFactories::register_window_attention` bindet relative
Biaswerte zusätzlich als trainierbare Skalare an deklarative
Attention-Slots. Die lokalen Namen `relative_bias.0`,
`relative_bias.1` usw. entsprechen den Distanzklassen.
Bestehende Parameteraliase können dieselbe Identität über
mehrere Slots teilen. Der Rückwärtslauf hält die ausgewählten
Keys fest und verwendet die Bias-Ableitungen des Tensor-Tapes.
Bei Materialisierung und SGD gelten die bestehenden
Prüfungen auf fehlende Namen, Wertebereiche und veraltete
Gradienten. Ein Test bindet dichte und adaptive Attention an
denselben Bias, vergleicht seine gemeinsame Ableitung mit
zentralen Differenzen und prüft das aggregierte Update.

Die [deklarative KV-Plansuche](experiments/attention-architecture-search.md)
kombiniert drei Cache-Kapazitäten mit vier Readouts. Alle zwölf
Kandidaten laufen über denselben typisierten Join und den
vorhandenen Attention-Adapter. Auf der Validierungsfront
liegen dichte Attention bei Kapazität 8 und 32 sowie das
Massenbudget bei Kapazität 64. Der synthetische Versuch
berichtet MSE, Vorzeichengenauigkeit, Cache-Größe und Score-Anzahl
über fünf Seeds. Er misst die Wirkung eines gegebenen
Abfrageschlüssels ohne trainierbare Parameter.

Der [familienübergreifende Abrufvergleich](experiments/associative-architecture-search.md)
ergänzt dieselbe Suche um drei lineare assoziative Speicher.
Retention 0,90 liegt mit 16 Zustandsskalaren auf der
Validierungsfront und verdrängt das dichte KV-Fenster der
Kapazität 8. Das volle KV-Fenster erzielt den niedrigsten Fehler.
Bei höherer assoziativer Retention steigt die Testgenauigkeit
des Vorzeichens, während sich der MSE bei fester Ausgabeskala
verschlechtert.

`LinearAssociativeMemory` bietet mit `AssociativeWriteRule::Delta`
eine fehlerkorrigierende Schreibregel auf derselben Matrix wie der
additive Speicher. Die Regel zieht die Vorhersage mit dem
Schreibschlüssel vom Zielwert ab und skaliert das korrigierende
äußere Produkt durch `1 + ||key||²`. Tests prüfen wiederholte
Schlüssel, orthogonale Schlüssel, den Nullschlüssel und die
Ableitungen einschließlich des Folgezustandssignals.

Der [gepaarte Abrufvergleich](experiments/delta-architecture-search.md)
ergänzt den bestehenden Suchraum um drei Delta-Varianten. Alle
drei senken gegenüber der jeweiligen additiven Referenz den MSE
und verringern zugleich die Vorzeichengenauigkeit. Der
zusätzliche Schreibaufwand ist separat dokumentiert.

[Lean-Nachweis zur Delta-Schreibregel](https://github.com/SirGator/NERVA_Math/blob/4762514/Token/Memory/Delta.lean)
beweist im reellen Modell die genaue Abnahme des Residuums am
Schreibschlüssel und die unveränderte Wirkung der Korrektur auf
orthogonale Abfragen. Zwei Zustände mit identischen Schreibfolgen
haben nach t Schritten höchstens den Faktor `(r²)^t` ihrer
ursprünglichen quadrierten euklidischen Distanz. Die Aussage
gilt auch bei wechselnden Schlüsseln und Values, solange beide
Speicher dieselben Eingaben erhalten. Ein Rust-Regressionstest
prüft die Schranke mit drei aufeinanderfolgenden Schreibvorgängen.

[NERVA Token](https://github.com/SirGator/Nerva-Token/commit/83a0471)
unterstützt beide assoziativen Schreibregeln in
`associative_memory_session`, `greedy_with_associative_memory`
und der Suffixauswertung. Der Readout schreibt zuerst die
aktuellen Features als Value. Query und Key sind dieselben
L2-normalisierten Features. Ein Nullvektor liefert einen
Nullschlüssel. Anschließend interpoliert die Sitzung das
assoziative Ergebnis mit dem bisherigen Readout vor dem
vorhandenen Vokabular-Head. Bei Breite d hält der
Sitzungsspeicher d² Skalare unabhängig von der Sequenzlänge.

Tests vergleichen beide Regeln mit dem Framework-Übergang,
prüfen Reset, reproduzierbare Generierung und stabile
Backbone-Topologie und -Gewichte. Der Token-Pfad führt diesen
Speicher auf der CPU aus.

[Das assoziative Token-Training](https://github.com/SirGator/Nerva-Token/commit/5fc87b6)
verwendet dasselbe normalisierte Query-Key-Paar wie die Inferenz.
Für beide Schreibregeln kann es die Retention und den
Vokabular-Head separat oder gemeinsam mit Embeddings und
kontinuierlichem Backbone trainieren. Die bestehende
Sequenz-BPTT reicht Gradienten durch den Speicherzustand und
die Feature-Normalisierung zurück. Präfixtoken bilden Zustand,
während nur der angegebene Suffix zum Verlust beiträgt. Am
Nullvektor hält der Rückwärtslauf den normalisierten Query-
und Key-Pfad fest und leitet den Value-Gradienten weiter.

Der Suffixverlust vor dem Update stimmt in den Tests mit
der Streaming-Auswertung überein. Das Readout-Training hält
den Backbone fest. Das gemeinsame Training ändert Gewichte
bei stabilen Synapsen-IDs.

Der [gepaarte Token-Vergleich](https://github.com/SirGator/Nerva-Token/blob/4579525/docs/benchmarks/associative-delayed-copy.md)
trainiert Basis, diagonalen Speicher und beide assoziativen
Schreibregeln mit fünf Seeds, zwei Verzögerungen und disjunkten
Splits. Die drei Speicher-Readouts haben die gleiche Zahl
trainierbarer Parameter. Bei Verzögerung 16 erreicht der
additive Speicher den niedrigsten Validierungsverlust. Auf
dem Testsplit erzielt die Basisvariante bei beiden
Verzögerungen den niedrigsten mittleren Verlust. Keine
Variante erreicht im Mittel die Zufallsreferenz der
synthetischen Kopieraufgabe.

Das [gepaarte CPU/CUDA-Profil](https://github.com/SirGator/Nerva-Token/blob/8ec2171/docs/benchmarks/associative-delayed-copy-cuda.md)
misst dieselben vier trainierten Readouts über fünf Seeds. Bei
Verzögerung 64 erreicht der Delta-Readout auf dem Ryzen 9 7900X
im Median rund 236.000 Token/s und mit CUDA-Backbone auf der RTX
3060 rund 25.000 Token/s. Die größte absolute Logit-Abweichung
über alle Validierungssequenzen liegt bei 2,861 × 10⁻⁶.
Der Kontextspeicher bleibt auf der CPU. Das Profil misst jeweils
eine aktive Sequenz mit einem 32-Neuronen-Backbone.

Die [Skalierungsmessung](https://github.com/SirGator/Nerva-Token/blob/96f06be/docs/benchmarks/associative-inference-scaling-cuda.md)
variiert die Backbone-Größe von 32 bis 1.024 Neuronen bei
vier internen Schritten und einer aktiven Sequenz.
Alle 16 Durchsatzmediane liegen auf der CPU höher.
Der Delta-Readout erreicht bei 1.024 Neuronen 3.309 Token/s
auf der CPU und 2.806 Token/s mit CUDA-Backbone. Seine
Kontextmatrix wächst von 64 auf 65.536 Skalare. Die maximale
Logit-Abweichung liegt bei 4,768 × 10⁻⁶. Das Profil misst
initialisierte Modelle einschließlich des CPU-Kontextpfads.

[Komprimierte assoziative Token-Schlüssel](https://github.com/SirGator/Nerva-Token/blob/ebe447a/docs/benchmarks/projected-associative-inference.md)
verwenden den bestehenden `BlockMean`-Mechanismus auf Query
und Key. Die Value-Breite bleibt erhalten. Bei Blockbreite 16
und 1.024 Neuronen sinkt die Kontextmatrix von 65.536 auf
4.096 Skalare. Der Durchsatz im gepaarten Inferenzprofil
steigt auf der CPU von 3.305 auf 7.871 Token/s und mit
CUDA-Backbone von 2.802 auf 5.494 Token/s. Die Tests prüfen
das verkürzte letzte Blocksegment, Reset und die Gleichheit
bei Blockbreite eins. Die Wirkung komprimierter Schlüssel
auf trainierte Readouts bleibt offen.

[Komprimiertes assoziatives Token-Training](https://github.com/SirGator/Nerva-Token/commit/ea83658)
unterstützt jetzt feste Blockbreiten im Readout- und gemeinsamen
Suffixtraining für beide Schreibregeln. Inferenz und Training
verwenden dieselbe Projektion. Der Rückwärtslauf addiert zuerst
die Gradienten von Query und Key, differenziert die
L2-Normalisierung und verteilt den resultierenden Gradienten mit
`BlockMean::backward` über die ursprünglichen Feature-Koordinaten.
Ein kürzerer Endblock erhält den passenden Divisor. Bei einem
Nullvektor wird der Normalisierungspfad festgehalten. Der direkte
Value-Gradient fließt auch dann zurück.

Zentrale Differenzen prüfen Blockbreiten eins, zwei und vier.
Ein Suffixvergleich prüft beide Schreibregeln mit komprimierten
Schlüsseln gegen die Streaming-Auswertung, stabile Synapsen-IDs
und die Gewichtsupdates bei gemeinsamem Training. Die bestehende
CPU-Studie mit Blockbreite eins reproduziert ihre CSV exakt.

Der [gepaarte Qualitätsvergleich](https://github.com/SirGator/Nerva-Token/blob/9e9aaea/docs/benchmarks/projected-associative-delayed-copy.md)
trainiert additive und Delta-Readouts mit Blockbreiten 1, 2, 4
und 8 auf denselben fünf Seeds und zwei Verzögerungen. Die
Kompression verkleinert die Kontextmatrix von 64 auf bis zu
8 Skalare. Der mittlere Testverlust steigt in allen zwölf
Kompressionsvergleichen gegenüber Blockbreite 1. Keine
komprimierte Variante liegt auf der Validierungsfront. Die
unveränderten Referenzen reproduzieren ihre vorherigen
Qualitätswerte pro Seed.

[Lean-Nachweise zu Blockmittelwerten](https://github.com/SirGator/NERVA_Math/commit/1313d77)
zeigen im reellen Modell, dass die Mittelwert-Rekonstruktion den
quadratischen Fehler unter konstanten Rekonstruktionen minimiert.
Bei beliebigen Blocklängen verschwinden zugleich alle Störungen,
die sich innerhalb jedes Blocks zu null summieren. Jeder
deterministische Readout, der nur die Blockmittelwerte derselben
Abfrage erhält, liefert bei festem Cache für ein solches Paar
denselben Wert. L2-Normalisierung hebt diese Kollision nicht auf.
Für verschiedene Zielwerte a und b beträgt die Summe der beiden
quadratischen Fehler mindestens `(a − b)² / 2`.

Der Rust-Test konstruiert ein kollidierendes Paar mit verkürztem
Endblock. Der komprimierte Readout liefert identische Vorhersagen,
der unkomprimierte Readout kann die beiden Abfragen unterscheiden.
Der Nachweis gilt für den eingefrorenen Cache. Er bestimmt weder
die Kollisionshäufigkeit noch den Einfluss auf Token-Logits, die
auch direkte Features und kontextabhängige Schreibvorgänge verwenden.

`BlockAffine` speichert pro Block den Mittelwert und die
Steigung entlang einer zentrierten linearen Achse. Ein
Einzelwert benötigt nur den Mittelwert. `BlockAffineReconstruct`
wertet diese Gerade an den ursprünglichen Positionen aus.
Beide Mechanismen lassen sich mit lokalen Pullbacks in
typisierten Plänen registrieren. Die Projektion und ihre
Rückführung verwenden die tatsächliche Länge des Endblocks.

Tests prüfen die Rekonstruktion einer linearen Folge und
die Gradienten eines Plans mit verkürztem Endblock gegen
zentrale Differenzen. Bei gleichem Budget von zwei Skalaren
unterscheiden zwei Mittelwertblöcke und ein affiner Block
jeweils verschiedene Eingabepaare. Der Vergleich prüft
konstruierte Kollisionen.

[Die Token-Anbindung](https://github.com/SirGator/Nerva-Token/commit/bda9b2d)
lässt Mittelwert und affine Koeffizienten über
`AssociativeKeyProjection` in Generierung, Suffixauswertung
und Training austauschen. Beide Varianten normalisieren Key
und Query nach der Projektion und behalten volle Values.
Die Rückwärtsrechnung verwendet die Ableitung der ausgewählten
Framework-Projektion. Die Tests prüfen zentrale Differenzen
und den Abgleich von Training und Streaming-Inferenz für
beide Schreibregeln.

Der [gepaarte Qualitätsvergleich](https://github.com/SirGator/Nerva-Token/blob/ae5f8f5/docs/benchmarks/affine-associative-delayed-copy.md)
vergleicht Blockmittelwerte und affine Projektionen mit 16
beziehungsweise 32 Kontextskalaren auf denselben fünf Seeds.
Affin senkt den mittleren Testverlust in fünf von acht
Vergleichen. Die vier Delta-Vergleiche gehören dazu. Keine
affine Variante erreicht die Validierungsfront. Die
Referenzen reproduzieren ihre vorherigen Qualitätswerte pro Seed.

[Lean-Nachweise zu affinen Blöcken](https://github.com/SirGator/NERVA_Math/commit/958584e)
beweisen im reellen Modell die Zentrierung der gleichmäßig
verteilten Blockachse und die geschlossene Formel für ihren
quadratischen Normteiler. Für Blöcke mit mindestens zwei
Positionen minimiert die affine Rekonstruktion den
quadratischen Fehler unter allen Geraden auf dieser Achse.
Eine Störung mit Summe null und linearem Moment null
verschwindet in beiden Koeffizienten. Ein Rust-Test prüft die
Orthogonalität und die Fehlerzerlegung mit Gleitkommatoleranz.
Die Schranke gilt für die Rekonstruktion einzelner Blöcke.
Die trainierten Token-Vergleiche bleiben davon eigenständige
experimentelle Evidenz.

`TypedSession::record_sequence` zeichnet mehrere Aufrufe
eines kompilierten Plans innerhalb eines expliziten
Schrittbudgets auf. Bei einem Fehler wird kein Zustandsupdate
dieser Sequenz veröffentlicht. Der Rückwärtslauf verbindet
die registrierten Pullbacks über die aufgezeichneten
Zustandsgrenzen. Er liefert Eingabe- und Parametergradienten
in Vorwärtsreihenfolge und die Gradienten des gemeinsamen
Anfangszustands. Der vorhandene Batch-Optimierer kann die
Parameterbeiträge pro Schritt direkt verarbeiten.

Die Tests prüfen den atomaren Abbruch, falsche Seed-Anzahlen,
den KV-Rückfluss über Ringpufferumläufe gegen zentrale
Differenzen und die Gleichheit des SGD-Updates mit einzelnen
Planaufzeichnungen. Die Aufzeichnung hält alle Schritt-Traces
bis zum Rückwärtslauf im Speicher.

`TypedSession::record_checkpointed_sequence` speichert Eingaben
und Zustände an Segmentgrenzen. Im Rückwärtslauf rekonstruiert
sie die Schritt-Traces jeweils eines Segments und reicht die
Zustandsgradienten an das vorherige Segment weiter. Das Replay
setzt voraus, dass Eingabe und gespeicherter Zustand die
Ausführung eindeutig bestimmen, einschließlich des Zustands
verwendeter Zufallsgeneratoren. Der Vorwärtslauf veröffentlicht
seinen Zustand erst nach erfolgreichem Abschluss der Sequenz.
Fehler melden den Schrittindex in der Gesamtsequenz.

Tests vergleichen die KV-Ausgaben und Zustandsgradienten über
Ringpufferumläufe für mehrere Segmentgrößen mit der vollständigen
Aufzeichnung. Ein weiterer Vergleich prüft das SGD-Update.

### Lean-Nachweis für Sequenz-Replay

`replay_eq_full` beweist für beliebige Segmentgrenzen die Gleichheit
der Anfangszustandskotangente und der geordneten Schrittbeiträge.
Das Modell setzt reine deterministische Übergänge und identische
lokale Pullbacks voraus. Die Ausgangsseeds sind den jeweiligen
Schritten zugeordnet. Die beiden Hilfssätze zeigen, wie sich die
Vorwärtsaufzeichnung und der Rückwärtslauf an einer Segmentgrenze
zerlegen. Der Satz verifiziert das abstrakte Kompositionsprinzip.
Die Übereinstimmung der Rust-Ausführung wird mit Integrationstests
geprüft, die Speicherkosten werden separat gemessen.
[Lean-Nachweis](https://github.com/SirGator/NERVA_Math/blob/d656465/Token/Execution/SequenceReplay.lean)

### CPU-Profil für Sequenz-Replay

`sequence_replay_profile` führt denselben deklarativen Plan mit dichtem
Attention-Readout und KV-Ringpuffer für alle Aufzeichnungsmodi aus. Der
Eingabestrom ist deterministisch. Jede Ausgabe erhält einen
Einsvektor als Kotangente. Die Ausgabesummen und die Summen der
Eingabegradienten stimmten innerhalb jeder Sequenzlänge über alle Modi
überein. Die Integrationstests prüfen die einzelnen Gradienten separat.

Release-Build unter Linux auf einem Ryzen 9 7900X, Fensterkapazität 128
und Schlüssel- sowie Wertbreite 32. Die Tabelle zeigt Mediane aus fünf
einzeln gestarteten Prozessen pro Konfiguration mit rotierender
Modusreihenfolge. Der Prozess-Spitzenspeicher stammt aus `wait4`
(`ru_maxrss`) und enthält auch Laufzeit, Ein- und Ausgaben sowie
Gradienten. Bei kleinen Werten kann die Startumgebung die
Messuntergrenze bestimmen.

| Schritte | Aufzeichnung | Vorwärts (ms) | Rückwärts (ms) | Spitzen-RSS (MiB) |
| ---: | :--- | ---: | ---: | ---: |
| 1.024 | vollständig | 15,16 | 23,43 | 36,08 |
| 1.024 | Segment 16 | 6,10 | 28,42 | 13,07 |
| 1.024 | Segment 64 | 5,62 | 28,84 | 13,07 |
| 1.024 | Segment 256 | 5,54 | 30,32 | 13,07 |
| 4.096 | vollständig | 60,57 | 100,78 | 138,26 |
| 4.096 | Segment 16 | 25,34 | 118,06 | 16,40 |
| 4.096 | Segment 64 | 23,52 | 119,37 | 13,07 |
| 4.096 | Segment 256 | 23,63 | 122,77 | 16,36 |

Die Rekonstruktion verlängerte in diesem Profil den Rückwärtslauf.
Die fehlende Trace-Aufzeichnung im Vorwärtslauf verkürzte diesen so
stark, dass die Summe der beiden gemessenen Phasen niedriger ausfiel.
Die Segmentgröße beeinflusst die Zahl der gespeicherten
Grenzzustände und der gleichzeitig rekonstruierten Schritt-Traces.
Die Messung betrifft diesen KV-Plan auf der CPU. GPU-Ausführung und
die Modellqualität trainierter Token-Architekturen waren außerhalb
dieser Messung.

Vom Framework-Repository aus reproduzierbar:

```bash
cargo build --release --locked --features tensor --example sequence_replay_profile
for steps in 1024 4096; do
  for trial in 0 1 2 3 4; do
    modes=(full 16 64 256)
    for ((offset = 0; offset < 4; offset++)); do
      mode=${modes[(trial + offset) % 4]}
      /usr/bin/time -f 'peak_rss_kib=%M' \
        target/release/examples/sequence_replay_profile "$steps" 128 32 "$mode"
    done
  done
done
```

Die CSV-Ausgabe enthält Modus, Schrittzahl, Fensterkapazität,
Breite, Vorwärts- und Rückwärtszeit in Millisekunden sowie die
beiden Kontrollsummen.

### Strukturelles Ausführungsbudget

Homogene und typisierte Pläne stellen neben dem Aufrufbudget eine
Obergrenze für Interpreter-Knotenbesuche bereit. Sie zählt auch
Kompositionsknoten und Identitätsarme in Fork/Join. Bedingungen
verwenden den größeren Zweig, Wiederholungen multiplizieren die
Kosten ihres Körpers. Die Prüfung bezieht sich auf den kompilierten
Plan, in dem wirkungslose Sequenzschritte entfernt sind.

Aufrufer können `validate_node_budget` vor dem Öffnen einer Session
verwenden. Ein Überlauf gilt für jedes darstellbare Budget als
Überschreitung. Die bestehende Kompilierung prüft weiterhin das
Callback-Budget. Beide Budgets erfassen weder die Laufzeit in
registrierten Callbacks noch die Kosten pro Ein- oder Ausgabekopie.
Regressionstests decken das Budget an der Grenze, arithmetischen
Überlauf und einen typisierten bedingten Fork/Join-Plan ab.

`PortRegistry::compile_bounded` und `MaterializedPlan::compile_bounded`
prüfen beide Obergrenzen in einem Schritt. Das Vergleichsprogramm für
Fenster-Attention und assoziative Speicher verwendet diesen Einstieg
für alle generierten Kandidaten im Modus `TokenInference`. Ein
Regressionstest prüft die Ablehnung beider Budgetverletzungen bei
materialisierten Trainingsplänen und führt den akzeptierten Plan
bis zum SGD-Update aus. Die aktuelle Sprachmodellimplementierung von
NERVA Token nutzt für ihren Backbone weiterhin `IterativeExecution`
mit dessen eigenen Iterationsgrenzen.

Der Lean-Satz `stays_within_budget` sichert die Obergrenze im
abstrakten Kostenmodell für alle Zweigentscheidungen ab. Auch
verschiedene Entscheidungen in aufeinanderfolgenden Wiederholungen
sind abgedeckt. Das formale Beispiel mit zwei leeren Fork-Armen
und 100 Wiederholungen ergibt wie der Rust-Regressionstest
301 Knotenbesuche. Der Lean-Build `lake build Token` wurde geprüft.
Die Umsetzung der Maschinenarithmetik bleibt durch die
Rust-Überlauftests abgedeckt.
[Lean-Nachweis](https://github.com/SirGator/NERVA_Math/blob/058ce33/Token/Execution/NodeBudget.lean)

### Kontinuierlicher Graph als deklarativer Mechanismus

`ContinuousGraph` bindet den vorhandenen kontinuierlichen
`IterativeExecution`-Graphen als typisierten Aufruf ein. Die
CPU-Ausführung nutzt dessen unveränderliche Vorlage, Routing und
internes Haltebudget. Temporäre Aktivität, langsamer Zustand,
Simulationszeit und Zufallsstrom werden über den bestehenden
Replay-Zustand pro Session geführt. Ein Reset startet wieder mit
Nullaktivität und dem konfigurierten Seed.

Der Integrationstest verwendet einen zyklischen Graphen mit
Slow State und Rauschen in einem budgetierten Fork/Join-Plan im
Modus `TokenInference`. Er vergleicht die Ausgaben mit dem nativen
Lauf und prüft unabhängige Sessions, Reset sowie Rollback bei einem
Fehler im nachgeschalteten Join. Der Adapter unterstützt derzeit
kontinuierliche CPU-Inferenz ohne gelernten Haltescorer. Ein
registrierter Pullback und die Nutzung als Backbone im
Sprachmodell stehen aus.

`MapMechanismError` verbindet Mechanismen mit unterschiedlichen
Fehlertypen über den gemeinsamen Fehlertyp eines Plans. Der Adapter
erhält Ports, Zustand, Effekte und vorhandene lokale Ableitungen.
Ein Integrationstest koppelt `ContinuousGraph` und
`MultiScaleMemory` in einem deklarativen Inferenzplan und
vergleicht die Ausgaben einer Sequenz schrittweise mit den nativen
Übergängen. Ungültige Neuronen-IDs bleiben als Graphfehler
erkennbar. Ein separater Vergleich prüft, dass der adaptierte
Speicher dieselben lokalen Gradienten liefert und Formfehler als
Speicherfehler weitergibt.

Mit dem Feature `training` kann `ContinuousGraph::register`
den vorhandenen kontinuierlichen BPTT-Kernel als lokalen
Pullback registrieren. Die CPU-Ausführung rekonstruiert dafür
den Lauf aus seinem gespeicherten Zustand. Die Gradienten
umfassen Eingabeamplituden in Portreihenfolge und die
Aktivitäts- sowie Slow-State-Kotangenten zwischen persistenten
Aufrufen. Bei getrennten Aufrufen endet der Zustandsgradient
am Reset. Die Graphparameter bleiben bei diesem Adapter fest.

Ein Regressionstest vergleicht Eingabegradienten einer
zweistufigen Sequenz mit zentralen Differenzen, einschließlich
doppelter Eingabeneuronen und beider Persistenzmodi. Vollständige
Aufzeichnung und Segment-Replay liefern im Test dieselben
Gradienten. Diskrete Routing- und Halteentscheidungen werden
während des Rückwärtslaufs festgehalten.

Der kontinuierliche Graph und der mehrskalige Speicher können
ihre Pullbacks jetzt in demselben Plan registrieren und ihre
konkreten Fehler in den gewählten Planfehlertyp überführen.
Ein Integrationstest legt den Ausgabeseed am Speicher am Ende
einer Sequenz an und vergleicht den Gradienten der ersten
Graphanregung mit zentralen Differenzen. Damit ist der Rückfluss
über Mechanismus- und Aufrufgrenzen für diese Komposition
numerisch geprüft. Graphparameter und Speicherretentionen
sind in diesen Registrierungen fest.

`PlanFactories::register_multiscale_memory` kann die Retention jeder
Skala als benannten Parameter `retention.<index>` materialisieren.
Der Speicher verwendet denselben lokalen Pullback wie bei fester
Retention. Der Test bindet zwei Skalen an einen gemeinsamen
Parameter, summiert die Beiträge über eine segmentweise
rekonstruierte Sequenz, prüft sie gegen zentrale Differenzen und
führt ein SGD-Update in der bestehenden Parametertabelle aus. Der
Zielfunktionswert des Testfalls sinkt nach dem Update.

`PlanFactories::register_continuous_graph_biases` wählt
trainierbare Bias-Offsets über stabile Neuronen-IDs aus.
Die Parameter `bias_offset.<id>` werden beim Materialisieren
in die bestehende kontinuierliche Runtime übernommen. Die
übrigen Offsets stammen aus der Graphvorlage. Jede Generation
besitzt einen eigenen Parameterschnappschuss. Der vorhandene
BPTT-Kernel liefert die Bias-Gradienten pro Zeile, die der Plan
als benannte Beiträge an den Optimierer weiterreicht.

Der Test vergleicht den Plan mit der nativen Runtime, prüft
den Bias-Gradienten über Segmentgrenzen gegen zentrale
Differenzen und bestätigt eine Verbesserung der Zielfunktion
nach einem SGD-Update. Synapsengewichte bleiben in dieser
Registrierung fest.

`PlanFactories::register_continuous_graph_parameters` kann
Bias-Offsets und Synapsengewichte gemeinsam trainieren.
Synapsen werden über `synapse_weight.<id>` adressiert. Die
Materialisierung validiert die nichtnegativen Magnituden und
rekonstruiert bei Gewichtsparametern die FP32-Kantentabelle.
Der BPTT-Kernel bleibt für die Ableitung zuständig. Der Adapter
ordnet seine Kantenbeiträge über die Synapsen-IDs den benannten
Planparametern zu.

Der Regressionstest prüft die Ablehnung negativer Magnituden,
die Übereinstimmung mit der nativen Runtime, zentrale
Differenzen für beide Parametertypen über Segmentgrenzen und
das gemeinsame SGD-Update auf dem zyklischen Testgraphen.

### Deklarative Generierung in NERVA Token

`TokenModel::greedy_declarative` führt den kontinuierlichen Backbone
und die bestehende Readout-Normalisierung in einem typisierten
CPU-Plan unter `TokenInference` aus. Optional ergänzt ein
Fork/Join den mehrskaligen State-Space-Speicher. Token-Einbettung,
Logit-Projektion und Greedy-Auswahl verwenden die vorhandenen
Token-Funktionen. Der Plan prüft Callback- und Knotenbudget.
Graph und Speicher erhalten pro Request frischen Zustand.
Die CPU-Variante unterstützt die eingebauten Halteregeln.

Der Test vergleicht generierte Token mit den nativen Greedy-Pfaden
mit und ohne Speicher. Er prüft außerdem wiederholte Requests,
ungültige Token und die unveränderte Aktivität, Zeit und
RNG-Position des aufrufenden Modells. Die Prüfung umfasst die
gewählten Testprompts und ist kein Vergleich der Modellqualität.
[Token-Implementierung](https://github.com/SirGator/Nerva-Token/commit/abfca02)

`TokenModel::evaluate_declarative_suffix` bewertet eine vollständige
Sequenz oder einen ausgewählten Zielabschnitt und gibt mittlere
Kreuzentropie sowie die Anzahl korrekter Greedy-Vorhersagen zurück.
Der unbewertete Präfix wärmt dieselbe isolierte Session auf.
Deklarative Generierung und Auswertung verwenden denselben Plan.
Der native Speicherpfad verwendet dieselbe Verlust- und
Trefferberechnung. Auf drei Modell-Seeds stimmen die
vollständigen Verlustberichte ohne Zusatzspeicher und die
Suffix-Berichte mit Mehrskalenspeicher mit den nativen Pfaden
überein. Das prüft Ausführungsparität auf Testsequenzen.
[Token-Auswertung](https://github.com/SirGator/Nerva-Token/commit/b06aeab)

Der Token-Kopierbenchmark misst native und deklarative Auswertung
paarweise auf denselben trainierten Modellen. Fünf Seeds, drei
Verzögerungen und getrennte Daten für Training, Validierung und
Test liefern 60 gepaarte Validierungs- und Testmessungen.
Die Auswertungsmetriken stimmten in allen Paaren überein.
Die deklarative Auswertung benötigte auf der CPU in den
Testgruppen median rund 18 bis 24 Prozent mehr Zeit,
einschließlich eines neuen Planaufbaus pro Sequenz. Der
Mehrskalenspeicher zeigte bei 20 Updates keinen konsistenten
Testverlustvorteil auf diesem synthetischen Datensatz.
[Messprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/84aeb6b/docs/benchmarks/declarative-copy-cpu.md)

`evaluate_declarative_batch` verwendet einen validierten Plan
für mehrere Sequenzen. Jede Sequenz erhält eine neue Session
mit eigener Aktivität, Speicherbank und RNG-Position. Ein
Regressionstest mit stochastischer Dynamik prüft Übereinstimmung
mit separaten Aufrufen und die Isolation doppelter Sequenzen
innerhalb des Batches. Im Kopierbenchmark stimmten alle drei
Auswertungspfade über 60 Gruppen überein. Das Teilen des
Plans änderte die mediane Testlaufzeit gegenüber dem Einzelplan
um weniger als zwei Prozent und ergab keinen konsistenten
Geschwindigkeitsgewinn.
[Batch-Messung](https://github.com/SirGator/Nerva-Token/blob/ac55c07/docs/benchmarks/declarative-copy-cpu.md)

Die kontinuierliche Graphvorlage kann eine CPU-Ausführung
direkt an einem Replay-Punkt starten. Das spart die vorherige
Initialisierung einer Nullzustands-Lane. Beim Neustart des
internen Haltebudgets wird das vorhandene Aktivitätspufferpaar
weiterverwendet. Der Kompatibilitätstest für Replay-Punkte
gilt für direkte und nachträgliche Wiederherstellung.
Der Regressionstest vergleicht den vollständigen Lauf eines
stochastischen Graphen mit langsamem Zustand und weist
inkompatible Parameter-Schnappschüsse zurück.

Im erneuten CPU-Kopierprofil blieben alle 60 Qualitätszeilen
über beide Framework-Stände gleich. Die deklarative
Batch-Auswertung lag gegenüber der vorherigen Messung je
Testgruppe median rund 2 bis 5 Prozent niedriger. Die
Framework-Stände wurden in getrennten Release-Läufen gemessen.

`DeclarativeReadout` wählt zwischen Backbone, mehrskaligem
State-Space-Speicher und assoziativem Gedächtnis. Der
assoziative Zweig setzt die vorhandene Schlüsselprojektion
und das lineare Gedächtnis als Sequenz in einen Fork/Join.
Er unterstützt vollständige, blockweise gemittelte und
affine Schlüssel sowie additive und Delta-Schreibregeln.
Die Token-Funktionen für Generierung, Suffix-Scoring und
Batch-Auswertung nutzen denselben Kompilierungspfad mit
beiden Ausführungsbudgets. Der native Pfad und der deklarative
Plan lieferten im Integrationstest dieselben Sequenzberichte
und generierten Token für alle sechs getesteten Kombinationen.
[Token-Implementierung](https://github.com/SirGator/Nerva-Token/commit/76b7d4b)

Die deklarative Token-Auswertung und Generierung unterstützen
jetzt auch kausale Fenster-Attention. Der Plan nutzt
`WindowMemory` und `WindowAttention` aus dem Framework.
Ein eigener Token-Schritt wendet die vorhandenen Q/K/V-Skalen
und optional RoPE an. Position und KV-Fenster sind Sessionzustand.
Dichte Attention, Top-k und Auswahl per Restmassenbudget
stehen mit demselben Backbone und denselben relativen
Positionsbiases zur Verfügung. Der CPU-Integrationstest
vergleicht Verlust und Trefferzahl mit der nativen Ausführung
über mehrere Ringpufferumläufe, mit und ohne aktivierte
Q/K/V-Skalen.
[Token-Implementierung](https://github.com/SirGator/Nerva-Token/commit/c7ac178)

Eine deklarative Ablationsstudie vergleicht den Backbone
allein, mehrskaligen State-Space-Speicher, assoziatives
Gedächtnis und Fenster-Attention auf demselben eingefrorenen
Token-Modell. Die Zusatzspeicher halten jeweils 32
FP32-Kontextwerte. Fünf Seeds, drei Verzögerungen und getrennte
Validierungs- und Testdaten ergeben 120 dokumentierte Zeilen.
Bei fest konfigurierten Kontexten erzielte State-Space im
Mittel den geringsten Testverlust. Die Trefferquoten aller
Varianten lagen bei rund 26 Prozent. Der Versuch misst
Inferenz-Ablation auf einer synthetischen Kopieraufgabe.
[Messprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/0d7d381/docs/benchmarks/declarative-context-ablation.md)

Der Folgeversuch trainiert Backbone und Kontext gemeinsam.
Alle Varianten starten pro Seed aus demselben Checkpoint und
erhalten dieselben Daten, Zielpositionen und 20 Batch-Updates.
Die deklarative CPU-Auswertung nutzt erneut 32 Kontextwerte
pro Zusatzspeicher. Die Parameterzahlen unterscheiden sich
durch die trainierten Retentionen. Beide Release-Läufe
reproduzierten die Qualitätsmetriken in allen 120 Zeilen.
State-Space lag im Mittel bei der Trefferquote vorn, dichte
Fenster-Attention beim Testverlust. Die absoluten Trefferquoten
lagen zwischen 25,67 und 27,67 Prozent.
[Messprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/99eb1c8/docs/benchmarks/declarative-context-joint.md)

`DeclarativeReadout::Cascade` verbindet mehrere Token-Kontexte
in einer geordneten Sequenz. Jede Stufe erhält die Features der
vorherigen Stufe und besitzt ihre eigenen Session-Slots. Damit
kann ein Plan auch mehrere Instanzen desselben Mechanismustyps
verwenden. Verschachtelte Kaskaden werden in derselben
Ausführungsreihenfolge aufgelöst. Die Aufruf- und Knotenbudgets
werden beim Kompilieren über alle Stufen geprüft. Die Tests
decken flache und verschachtelte Pläne, unterschiedliche
Reihenfolgen, wiederholte Speicherstufen und isolierte
Sessions innerhalb eines Batches ab.
[Token-Implementierung](https://github.com/SirGator/Nerva-Token/commit/059e156)

Die Kaskadenablation kombiniert zwei Speicher mit je 16
FP32-Kontextwerten und vergleicht beide Reihenfolgen mit den
Einzelstufen und den bisherigen Referenzen. Der Backbone bleibt
pro Seed und Verzögerung eingefroren. In den 240 Ergebniszeilen
zeigt die Reihenfolge State-Space → assoziativ für alle drei
Verzögerungen einen geringeren mittleren Testverlust als die
umgekehrte Reihenfolge. Der einzelne State-Space-Speicher mit
32 Werten erzielt in diesem Versuch einen niedrigeren Verlust
und eine kürzere CPU-Laufzeit als beide Kaskaden.
[Messprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/bc9f052/docs/benchmarks/declarative-context-cascade.md)

`DeclarativeReadout::Parallel` setzt zwei Kontextzweige über
demselben Feature-Vektor zusammen und mischt ihre Ausgaben mit
einem Gewicht in [0, 1]. Beide Zweige aktualisieren eigene
Session-Zustände, auch bei einem Mischgewicht am Rand des
Intervalls. Kaskaden und parallele Zweige lassen sich
verschachteln. Der Plan prüft die Porttypen, getrennte Slots,
Aufrufbudget und Knotenbudget vor der Ausführung. Die
CPU-Ausführung verarbeitet die Fork-Arme in Reihenfolge.
Die Integrationstests prüfen identische Zweige, vertauschte
Zweige mit komplementären Gewichten, den Randfall einer
einseitigen Mischung und die Isolation mehrerer Sequenzen.
[Token-Implementierung](https://github.com/SirGator/Nerva-Token/commit/b67e34b)

Der Parallelvergleich verwendet dieselben beiden 16-Werte-Stufen
wie die Kaskaden, mischt aber ihre Ausgaben auf derselben
Eingabe gleichgewichtet. In 270 Validierungs- und Testzeilen
reproduziert der Lauf die bisherigen Referenzwerte. Die
parallele Variante erzielt bei Verzögerung 0 und 16 einen
kleineren Testverlust als beide Kaskaden, bei 64 kehrt sich
dies um. Der einzelne State-Space-Speicher bleibt in diesem
Versuch bei gleichem Zustandsspeicher in allen drei
Verzögerungsgruppen schneller und verlustärmer.
[Messprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/459b0f4/docs/benchmarks/declarative-context-cascade.md#parallele-mischung)

`DeclarativeReadout::Conditional` wählt pro Token anhand
einer RMS-Schwelle zwischen zwei Kontextplänen. Der ungewählte
Zweig behält seinen Zustand. Dadurch zählt eine eventuell
vorhandene Attention-Position nur Aufrufe ihres Zweigs.
Die Typprüfung validiert beide Zweige. Die Laufzeitbudgets
berücksichtigen je Kostenart den größeren Zweig und die
Entscheidung selbst. Ein Test mit wechselnder Route prüft
die getrennten Speicherverläufe und das Budget. Ein weiterer
Test prüft die Parität mit direkten Kontexten, wenn die
Schwelle durchgehend denselben Zweig auswählt. Die diskrete
Entscheidung ist in diesem Inferenzadapter nicht trainierbar.
[Token-Implementierung](https://github.com/SirGator/Nerva-Token/commit/313851c)

Homogene und typisierte Sessions bieten mit `run_profiled`
eine Ausführung mit Zählern für tatsächliche Callback-Aufrufe,
Interpreter-Knotenbesuche und Wahr/Falsch-Entscheidungen je
registriertem Prädikat. Der Bericht hält keine Vorwärtswerte
oder Zustandskopien. Er entsteht nur bei einem erfolgreichen
Lauf. Damit lassen sich statische Obergrenzen mit den
tatsächlich gewählten Routen vergleichen. Tests decken
wiederholte Prädikate, Fork/Join, einen heterogenen
Attention-Plan und Rollback bei einem Join-Fehler ab.

`evaluate_declarative_batch_profiled` liefert pro Token-Sequenz
zusätzlich zum Verlust und zur Trefferzahl das statische
Pro-Token-Budget, die tatsächlich ausgeführten Token-Schritte
sowie Callback-, Knoten- und Prädikatzähler. Der unbewertete
Präfix zählt zur Ausführung. Arbeit innerhalb der Callback-Funktionen
wie interne Graphiterationen ist in diesen Zählern nicht enthalten.
Der Regressionstest prüft identische Qualitätsberichte mit und
ohne Profilierung. Die günstigere Route benötigt in der
Testkonfiguration drei statt der maximal fünf Callbacks pro Token.
Die Zähler bleiben pro Sequenz isoliert.
[Token-Implementierung](https://github.com/SirGator/Nerva-Token/commit/d4d49df)

Der RMS-Routing-Versuch bestimmt die Schwelle pro Backbone
ausschließlich aus Trainingssequenzen und misst auf getrennten
Validierungs- und Testdaten. In den 90 Ergebniszeilen stimmen
profilierte und unprofilierte Qualitätswerte überein. Bei
Verzögerung 16 und 64 spart das Routing rund 10 und 14 Prozent
der Callbacks gegenüber ständig aktivem State-Space-Speicher.
Bei Verzögerung 0 bleibt der Aufrufaufwand praktisch gleich.
Der ständig aktive Speicher erzielt bei allen drei
Verzögerungen den kleineren Testverlust.
[Messprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/cf584a8/docs/benchmarks/declarative-context-routed.md)

Der Lean-Nachweis für harte Schwellen trennt zwei Fälle.
Eine Störung des Scores unterhalb seines Abstands zur Schwelle
erhält die Route. Beim Überschreiten der Schwelle enthält die
Schranke im skalaren Modell zusätzlich den Ausgabesprung der
beiden Zweige am Grenzwert. Stimmen die Zweige dort überein,
gilt ihre gemeinsame Lipschitz-Schranke auch für den Router.
Bei einer positiven Lücke existieren beliebig kleine
Score-Änderungen mit mindestens der halben Lücke als
Ausgabeänderung. Der Nachweis setzt skalare Score-Eingaben und
die angegebenen Zweigschranken voraus. Die Stabilität einer
ganzen zustandsbehafteten Token-Sequenz ist davon eigenständig
zu untersuchen. `lake build Token` war erfolgreich.
[Lean-Nachweis](https://github.com/SirGator/NERVA_Math/commit/8ddc081)

`DeclarativeReadout::SoftGate` mischt zwei Kontextzweige mit
einer Sigmoid-Funktion aus Feature-RMS, Zentrum und positiver
Breite. Beide Zweige lesen dieselben Features und aktualisieren
bei jedem Token ihre privaten Zustände. Der Plan nutzt
verschachteltes Fork/Join, um die ursprünglichen Features zur
Mischung zu führen. Im Gegensatz zur bedingten Variante trägt
das Budget beide Zweige. Die Tests prüfen die Mischung am
Zentrum und darüber, verzweigte Speicherzustände über mehrere
Aufrufe, Reset, Budget und verschachtelte Kontexte. Zentrum und
Breite sind in der Inferenzkonfiguration fest.
[Token-Implementierung](https://github.com/SirGator/Nerva-Token/commit/2547b4b)

Für das weiche RMS-Gate beweist Lean eine Störungsschranke
im reellen Modell. Der Beitrag der Gewichtsänderung ist durch
den Abstand der Zweigausgaben und die Gate-Empfindlichkeit
`1 / (4 * Breite)` begrenzt. RMS hat bei Breite `n > 0`
bezüglich der euklidischen Norm den Faktor `1 / sqrt(n)`.
Wenn beide Zweigfunktionen die Lipschitz-Konstante `L` und
einen gleichmäßig beschränkten Abstand `B` haben, besitzt
ihre adaptive Mischung die Schranke
`L + B / (4 * Breite * sqrt(n))`. Die Aussage gilt für
einen reellen Mischschritt unter diesen Annahmen. Für die
gesamte rekurrente Sequenz wären zusätzlich Schranken
für die Zustandsübergänge nötig.
`lake build Token` war erfolgreich.
[Lean-Nachweis](https://github.com/SirGator/NERVA_Math/commit/370601a)

Der Gate-Vergleich ergänzt die harte RMS-Schwelle um ein
weiches Gate und eine feste 50:50-Mischung. Beide
Mischvarianten aktualisieren denselben Speicher bei jedem Token.
Zentrum und Breite des weichen Gates stammen ausschließlich aus
Trainingsmerkmalen. In 150 Ergebniszeilen reproduziert der Lauf
die bisherigen Referenzen. Das weiche Gate erzielt durchgehend
einen geringeren Testverlust als die harte Route, aber einen
höheren Verlust und mehr CPU-Aufwand als die feste Mischung.
Der ständig aktive Speicher bleibt beim Testverlust vorn.
[Messprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/30c93f5/docs/benchmarks/declarative-context-routed.md#weiches-gate-und-feste-mischung)

`RmsGate` und `GateBranches` stellen die weiche RMS-Mischung
als wiederverwendbare Framework-Joins bereit. Der lokale Pullback
liefert Gradienten für das Steuersignal, beide Zweigausgaben,
Zentrum und Breite. Bei RMS null verwendet er einen dokumentierten
Null-Subgradienten. Der registrierte Join reicht die Portgradienten
weiter und behandelt Zentrum und Breite als feste Konfiguration.
Zentrale Differenzen prüfen alle lokalen Gradienten und den
Rückfluss durch einen zusammengesetzten Fork/Join-Plan mit
gemeinsamem Eingang. Der deklarative Token-Pfad verwendet
denselben Framework-Join für die Inferenz.

`PlanFactories::register_rms_gate` materialisiert den
RMS-Mechanismus mit den benannten Parametern `center` und
`width`. Ein typisierter Join verbindet Steuersignal und
Zweigausgaben und verteilt die Eingabekotangente zurück auf
die Quellports. Der bestehende Planoptimierer verarbeitet die
beiden Parameterbeiträge. Der Integrationstest prüft beide
Ableitungen mit zentralen Differenzen über eine Sequenz mit
Segment-Replay und bestätigt eine Verbesserung der
Zielfunktion nach einem SGD-Schritt. Token-Inferenz nutzt
weiterhin die feste Konfiguration des vorhandenen Joins.

`train_declarative_memory_gate` passt Zentrum und Breite
eines weichen Token-RMS-Gates mit der mittleren
Next-Token-Kreuzentropie eines Zielabschnitts an. Der
deklarative Backbone liefert eingefrorene Features. Die
mehrskalige Speicherbank läuft pro Sequenz vom Nullzustand an.
Der benannte Planoptimierer trainiert nur die beiden
Gate-Parameter mit Segment-Replay. Der Integrationstest
vergleicht den Verlust mit der deklarativen Inferenz, prüft
beide Verlustgradienten mit zentralen Differenzen und
bestätigt einen fallenden Testzielwert nach einem SGD-Schritt.
Die live gehaltene Modellaktivität und der Zufallsstrom
bleiben beim Fit unverändert.
[Token-Implementierung](https://github.com/SirGator/Nerva-Token/commit/f2cfb9f)

Der Gate-Fit wurde auf fünf Seeds und drei Kopierverzögerungen
mit getrennten Trainings-, Validierungs- und Testsequenzen
gemessen. Zwanzig zusätzliche SGD-Updates an Zentrum und
Breite senkten den Trainingsverlust in allen 15 Läufen.
Der mittlere Testverlust verbesserte sich gegenüber der
kalibrierten Initialisierung nur bei Verzögerung 64 geringfügig.
Die durchschnittliche Trefferquote blieb gleich. Feste
Mischung und ständig aktiver Speicher erzielten weiterhin
den geringeren mittleren Testverlust. Zwei Release-Läufe
reproduzierten die Qualitätsmetriken aller 180 Ergebniszeilen.
[Messprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/0bcbd34/docs/benchmarks/declarative-context-routed.md#trainiertes-weiches-gate)

Das deklarative Token-Inferenzarchiv (Version 10) speichert
Modell, Vokabular und verschachtelten Readout in einer Datei.
Die Kontextgrammatik wird als flache Operationsfolge mit
geprüfter Baumtiefe rekonstruiert. Export und Import
validieren den Readout gegen die Modellports und
Inferenzregeln. Der Test prüft identische Berichte und
generierte Token nach Laden eines verschachtelten Plans mit
Attention, assoziativem Speicher, State-Space und weichem Gate.
Dies gilt im Test für FP32 sowie INT8-Einbettungen und
-Vokabularkopf. Der separate INT8-Synapsenexport bleibt in
seinem bestehenden Archivformat. Fehlerhafte oder abgeschnittene
Kontextdaten werden zurückgewiesen.
[Token-Implementierung](https://github.com/SirGator/Nerva-Token/commit/32b8d57)

Version 11 des deklarativen Inferenzarchivs kombiniert
den Readout-Plan mit den bestehenden INT8-Synapsencodes.
Der Ladepfad stellt den gemeinsamen Graphen her und bewahrt
seinen kompakten Amplitudenpuffer auch bei Ausführung des
deklarativen Plans. Der Test vergleicht Berichte und generierte
Token mit dem Modell nach expliziter Synapsenrundung. Im
Testgraphen sinken Archivgröße und Amplitudenspeicher mit
FP32- ebenso wie mit INT8-Einbettungen und -Vokabularkopf.
Die CPU-Prüfung umfasst weiterhin die älteren Archivvarianten.
Der GPU-spezifische Test bleibt als hardwareabhängig markiert.
[Token-Implementierung](https://github.com/SirGator/Nerva-Token/commit/632235d)

`ContinuousGraph` kann ein CUDA-Backend über Replay-Grenzen
hinweg wiederverwenden. NERVA Token reicht sein ausgewähltes
Backend an den deklarativen Backbone weiter. Der GPU-Test
vergleicht nach INT8-Archivimport native und deklarative
Ausführung mit dem kompakten CUDA-Kernel. Auf einer RTX 3060
stimmten Verlust, Treffer und generierte Tokens im Test überein.
Im Profil mit 32 und 256 Neuronen blieb die CPU für die
seriellen Sequenzen schneller. Die größte absolute
Verlustabweichung beim CPU/GPU-Vergleich lag bei rund
`1,19e-7`. Speichermechanismus und Plansteuerung liefen
in diesem Profil auf dem Host.

Die gepackte deklarative Token-Auswertung berechnet
Backbone-Schritte mehrerer Sequenzen gemeinsam über die
vorhandene iterative Laufzeit. Pro Sequenz bleibt eine eigene
typisierte Kontext-Session erhalten. Der CPU-Test prüft exakte
Parität bei unterschiedlich langen Sequenzen und Rauschen.
Ein GPU-Test prüft den geladenen INT8-Graphen auf der RTX 3060.
Im selben CPU/GPU-Profil beschleunigte die gepackte
Ausführung den seriellen CUDA-Pfad bei 32 und 256 Neuronen
um die Faktoren 5,9 und 2,2. Bei 256 Neuronen lag gepacktes
CUDA vor serieller CPU-Ausführung. Die gepackte CPU blieb
bei beiden getesteten Größen am schnellsten.
[Token-Messprotokoll](https://github.com/SirGator/Nerva-Token/blob/9d6e133/docs/benchmarks/declarative-cuda.md#gepackte-deklarative-batch-auswertung)

Der deklarative Skalierungslauf vergleicht 32 bis 4.096
Neuronen und Batchbreiten von 1, 4 und 15 auf CPU und CUDA.
In den 60 Rohdatenzeilen stimmen Trefferzahlen überein.
Die größte beobachtete Verlustabweichung liegt bei
`4,77e-7`. Gepacktes CUDA ist bei 1.024 Neuronen und
15 Sequenzen sowie bei 4.096 Neuronen und mindestens
vier der getesteten Sequenzen schneller als gepackte CPU.
Bei einer einzelnen Sequenz bleibt die CPU in allen vier
gemessenen Graphgrößen schneller. Der Befund gilt für
das Profil mit festem Verbindungsgrad und vier
internen Iterationen auf der getesteten Hardware.
[Token-Messprotokoll](https://github.com/SirGator/Nerva-Token/blob/5ddba9b/docs/benchmarks/declarative-cuda.md#skalierung-nach-graphgröße-und-batchbreite)

Der Integrationstest führt einen Sensory-Graphen ereignisbasiert aus
und übernimmt ihn über `TokenModel::from_network` in die kontinuierliche
Runtime. Er prüft Neuronen-IDs, Synapsen-IDs, Kantenendpunkte, Gewichte
und Aktivierungsstatus der Synapsen. Auf diesem Graphen erzeugen native
und deklarative CPU-Inferenz mit mehrskalig gefiltertem Readout dieselbe
Tokensequenz. Eine dazwischen ausgeführte zweite Session beeinflusst
die Wiederholung der ersten Session nicht. Der Test prüft ebenfalls,
dass die deklarative Ausführung Graph und Laufzeitzustand unangetastet
lässt. Die Evidenz umfasst einen kleinen Graphen und CPU-Inferenz.
[Integrationstest](https://github.com/SirGator/Nerva-Token/blob/2e34881/tests/declarative_sensory.rs)

### Eingabestörungen im diagonalen Gedächtnis

Lean beweist für eine diagonale Speicherkoordinate über den reellen
Zahlen, dass eine Eingabeabweichung nach k identischen Folgeeingaben
mit dem Faktor `r^k (1-r)` im Zustand verbleibt. Für `0 ≤ r ≤ 1`
gilt zusätzlich eine gleichmäßige Fehlerschranke. Die maximale
Abweichung des Anfangszustands und der paarweisen Eingaben begrenzt
die Abweichung nach jeder gleich langen Folge. Damit lassen sich
Retentionen hinsichtlich Impulsverhalten und Stabilität vergleichen.
Gleitkommafehler und Modellqualität liegen außerhalb dieser Sätze.
`lake build Token` war erfolgreich.
[Lean-Beweise](https://github.com/SirGator/NERVA_Math/blob/c22e93d/Token/Memory/InputSensitivity.lean)

Die Folgesätze erfassen den mehrskaligen Token-Readout vor der
Vokabularprojektion. Über den reellen Zahlen bleibt dieselbe
Fehlerschranke für das arithmetische Mittel der Speicherbänke und
dessen konvexe Mischung mit der aktuellen Rohaktivierung erhalten.
Der Sequenzsatz umfasst unterschiedliche Retentionen je Bank im
Intervall `[0, 1]` und berücksichtigt die aktuelle Eingabe sowohl
beim Zustandsupdate als auch im Readout. `lake build Token` war
erfolgreich.
[Lean-Beweise](https://github.com/SirGator/NERVA_Math/commit/0c43752)

Typisierte Plan-Sessions lassen sich mit `TypedSession::fork` vom
aktuellen Zustand aus verzweigen. Beide Sessions verwenden denselben
validierten Plan und dieselben registrierten Parameter. Ihre
Zustandsübergänge und Resets sind unabhängig. Dadurch können
Architekturversuche verschiedene Eingabefortsetzungen vom selben
Kontext aus vergleichen. Der Port-Integrationstest prüft dies mit
heterogenen parallelen Zweigen, einer Bedingung, fehlerhaftem Join und
Reset. Die drei Port-Tests und gezieltes Clippy liefen mit allen Features.

Token verwendet die Session-Verzweigung für `greedy_declarative_branches`.
Der gemeinsame Präfix läuft einmal. Jede vorgegebene Fortsetzung
übernimmt danach den Speicherkontext und die Position im Zufallsstrom
und erzeugt unabhängig weitere Tokens. Der Regressionstest prüft
exakte Gleichheit mit einzeln wiederholten Prompts bei kontinuierlichem
Rauschen und mehrskalig gefiltertem Readout, einschließlich leerer und
doppelter Fortsetzungen. Alle zwölf Tests der deklarativen Generierung
liefen mit allen Features.
[Implementierung und Tests](https://github.com/SirGator/Nerva-Token/commit/6ab2c38)

Der CPU-Vergleich für gemeinsame Präfixe umfasst 144 Messpaare mit
drei Seeds. In jedem Messpaar stimmen alle erzeugten Tokens überein.
Bei 64 Präfix-Tokens und 16 Fortsetzungen sinkt der Aufwand von 1.216
auf 256 Token-Übergänge. Auf dem Ryzen 9 7900X lagen die medianen
Beschleunigungen bei 4,77× für 32 Neuronen und 4,80× für 256
Neuronen. Bei nur einer Fortsetzung lagen die Faktoren über alle
getesteten Größen zwischen 1,00× und 1,02×.
[Benchmark und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/3e9a23d/docs/benchmarks/declarative-branches-cpu.md)

Der gleiche Präfix-Vergleich auf einer GeForce RTX 3060 liefert in
allen 144 GPU-Messpaaren identische Fortsetzungen für getrennte
Ausführung und Präfix-Wiederverwendung. Bei 64 Präfix-Tokens und
16 Fortsetzungen war die Wiederverwendung 4,86× schneller bei 32
Neuronen und 4,82× bei 256. Die CPU blieb für diese sequenziell
ausgeführten Fortsetzungen in allen zwölf Messkonfigurationen
schneller als CUDA.
[Messprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/b6ba44c/docs/benchmarks/declarative-branches-cpu.md#cuda-vergleich)

Der gepackte Generierungspfad übernimmt den Präfixzustand und
verarbeitet gleich lange Fortsetzungen gemeinsam im vorhandenen
Backbone. Jede Fortsetzung behält ihren eigenen Kontext- und
Rauschzustand. Die Tests decken gemischte Suffixlängen, leere
Suffixe und Rauschen ab. Pro Backend stimmen in 144 Benchmark-
Messpaaren alle erzeugten Tokens zwischen den drei Pfaden überein.
Bei 16 Fortsetzungen war die gepackte Ausführung auf der RTX 3060
je nach Präfixlänge und Graphgröße 1,77× bis 6,15× schneller
als der sequenzielle CUDA-Pfad mit gemeinsamem Präfix. Die gepackte
CPU lag in diesen vier Konfigurationen weiterhin vorn.
[Messprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/156e288/docs/benchmarks/declarative-branches-cpu.md#gepackte-fortsetzungen)

Der Skalierungslauf mit 1.024 und 4.096 Neuronen sowie bis zu
32 verschiedenen Fortsetzungen erweitert den CPU-/CUDA-Vergleich.
Bei 4.096 Neuronen und 32 Fortsetzungen lag gepacktes CUDA bei
206,65 ms gegenüber 220,19 ms auf der CPU. Der GPU-Median war
für jeden der drei Seeds niedriger. Bei 16 Fortsetzungen war der
Unterschied kleiner und wechselte je nach Seed. Auf jedem Backend
lieferten die drei Generierungspfade in sämtlichen 72
Messwiederholungen dieselben Tokens.
[Messprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/6022e9e/docs/benchmarks/declarative-branches-cpu.md#größere-graphen)

Gepackte Generierung verarbeitet nun Suffixe unterschiedlicher Länge
gemeinsam. Jede Fortsetzung wechselt unabhängig von vorgegebenen
Tokens zur Generierung und behält bei der Verdichtung ihren
Graph-, Kontext- und Rauschzustand. Die Ausgabe bleibt in Eingabereihenfolge.
Alle zwölf Tests zur deklarativen Generierung bestanden. In jeweils
144 CPU- und CUDA-Messwiederholungen stimmten die Tokensequenzen
zwischen einzeln ausgewerteten Prompts, sequenzieller
Präfix-Wiederverwendung und gepackter Ausführung überein.
[Benchmark und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/cfaf34a/docs/benchmarks/declarative-branches-cpu.md#gemischte-suffixlängen)

Lean formalisiert die Arbeit eines Batches mit gemischten
Fortsetzungslängen. Die Summe der aktiven Batchbreiten entspricht
genau der Summe der Fortsetzungslängen, sofern der Horizont alle
Fortsetzungen abdeckt. Gegenüber einem bis zum Horizont aufgefüllten
Batch spart das Entfernen fertiger Fortsetzungen genau deren
ungenutzte Positionen. Bei n Fortsetzungen spart ein geteilter
Präfix zusätzlich n − 1 Präfixdurchläufe. Die Aussagen zählen
Token-Übergänge und machen keine Aussage über interne Graph-Schritte
oder Laufzeit. `lake build Token` war erfolgreich.
[Lean-Beweise](https://github.com/SirGator/NERVA_Math/commit/eec4fd3)

Die gepackte Generierung bietet nun ein optionales Laufzeitprofil.
Es erfasst Token-Wellen, tatsächliche Token-Übergänge, größte
Batchbreite und interne Iterationen. Die Summe der Iterationen über
alle Fortsetzungen und die Summe der jeweiligen Wellenmaxima
werden aus den Inferenzberichten berechnet. Der Regressionstest
verifiziert exakte Zählwerte für gemischte Suffixlängen bei fester
Tiefe. Ein Unit-Test prüft die Aggregation verschiedener Haltepunkte.
[Implementierung und Tests](https://github.com/SirGator/Nerva-Token/commit/af28142)

Der Halteregeln-Versuch vergleicht feste Tiefe vier mit zwei
Konvergenztoleranzen auf CPU und CUDA. Bei Toleranz 0,01 liefen fast
alle internen Schritte weiter, und die Wellenmaxima blieben gleich.
Bei Toleranz 0,1 sank die mediane Summe interner Schritte pro Batch
um rund ein Viertel. Die generierten Fortsetzungen änderten sich
dabei im Median in 10 bis 11 von 16 Fällen. Die gepackte und
sequenzielle Ausführung stimmten innerhalb jeder Halteregel überein.
Der Versuch verwendet untrainierte Modelle und synthetische Prompts.
[Benchmark und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/d9a9fa1/docs/benchmarks/declarative-halting.md)

Der trainierte Halteregeln-Versuch auf einer Kopieraufgabe verwendet
drei Seeds und getrennte Trainings-, Validierungs- und Testsequenzen.
Die auf der Validierung gewählte Regel reduzierte die mediane
CPU-Testzeit bei Verzögerung vier von 716 auf 511 µs und bei
Verzögerung 16 von 1.591 auf 649 µs. Die Trefferzahl blieb jeweils
45 von 180. Damit lag der Testwert unter der Erwartung für
gleichverteiltes Raten unter den drei Nutzsymbolen. Die Versuche
belegen daher keine Erhaltung erlernter Kopierfähigkeit.
[Benchmark und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/977cbc1/docs/benchmarks/declarative-halting.md#auswertung-nach-training-auf-einer-kopieraufgabe)

Der gepaarte Top-1-Attention-Versuch mit einem Positionshinweis
für den bekannten Kopierabstand erreicht bei fester Tiefe 176 von
180 Testtreffern und mit der auf der Validierung gewählten
Konvergenzregel 180 von 180. Die mediane CPU-Testzeit sinkt je nach
Verzögerung von 780 auf 496 µs beziehungsweise von 1.574 auf
805 µs. Ohne Positionshinweis bleiben beide Regeln unter der
Zufallsreferenz. Das Ergebnis gilt für den positionsgestützten
Abruf und die geprüften Verzögerungen.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/f0005ff/docs/benchmarks/declarative-halting.md#top-1-attention-mit-und-ohne-positionshinweis)

Der zusätzliche Test mit freier Greedy-Generierung verwendet nur
den Prompt bis zum letzten Trennzeichen. Mit Positionshinweis
erzeugt Top-1-Attention bei jeder geprüften Verzögerung mit
adaptiver Halteregel 45 von 45 vollständigen Kopien, gegenüber
41 von 45 bei fester Tiefe. Diagonaler Speicher und Top-1 ohne
Positionshinweis erzeugen keine vollständige Kopie. Verluste,
Trefferzahlen und Regelauswahl bei Teacher Forcing wurden im
erweiterten Lauf exakt reproduziert.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/231be81/docs/benchmarks/declarative-halting.md#freie-generierung-auf-dem-testsplit)

Lean charakterisiert den Einfluss eines additiven Positionsbias auf
Top-1-Attention. Ein sichtbarer Key gewinnt strikt genau dann, wenn
sein Biasvorsprung gegenüber jedem Rivalen dessen Vorteil im
Inhaltsscore übersteigt. Sind alle Inhaltsscores betragsmäßig durch
B beschränkt, genügt ein Biasabstand größer als 2B. Bei kleinerem
oder gleichem Abstand können zulässige Scores einen Gleichstand
oder einen Sieg des Rivalen erzeugen. Das Modell verwendet reelle
Scores und überträgt die Aussage auf den ausgewählten Value.
Die Schranke B wurde für die trainierten Kopiermodelle nicht
bestimmt. `lake build Token` war erfolgreich.
[Lean-Beweise](https://github.com/SirGator/NERVA_Math/commit/e99aeaa)

Die Host-Attention-Diagnose misst den Abstand des erwarteten
Kopier-Keys zu allen sichtbaren Rivalen. Die aus der pauschalen
Inhaltsschranke abgeleitete Biasreserve ist in allen gemessenen
Konfigurationen negativ. Mit Positionshinweis und adaptiver
Halteregel liegt der tatsächliche Mindestabstand bei beiden
Verzögerungen über 0,19 in jeweils 180 Testabfragen. Mit fester
Tiefe fällt er auf −0,74. Damit unterscheiden sich die beobachteten
Auswahlentscheidungen trotz identischer trainierter Biasparameter.
[Messprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/361529e/docs/benchmarks/declarative-halting.md#score-abstände-am-richtigen-kopier-key)

Der Zusatzvergleich zur adaptiven Halteregel kontrolliert die
ausgeführte Tiefe mit konstant einem, zwei oder drei Schritten je
Token. Drei Schritte sind die kürzeste konstante Tiefe, die das
Validierungskriterium erreicht. Sie liefern bei beiden Verzögerungen
genau wie die adaptive Regel 45 von 45 vollständigen Testkopien.
Die adaptive Regel spart gegenüber konstant drei Schritten rund
26 % beziehungsweise 47 % interne Schritte einschließlich des
Prompts. Die Zahlen stammen aus der seriellen Host-Diagnose des
positionsgestützten Top-1-Readouts.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/b6e3d92/docs/benchmarks/declarative-halting.md#kontrolle-mit-konstanter-verkürzter-tiefe)

Der Transferlauf prüft die für Verzögerung 16 trainierten Modelle
auf vier ungesehenen Abständen und denselben 15 zurückgehaltenen
Test-Payloads je Seed. Ein eingefrorener Positionsbias ergibt bei
fester und adaptiver Halteregel jeweils null vollständige Kopien.
Wird der gelernte Biaswert gezielt an den neuen Abstand verschoben,
steigt die Zahl bei jedem Abstand auf 41 von 45 mit fester Tiefe
und 45 von 45 mit adaptiver Tiefe. Der Wiederholungslauf reproduzierte
alle Werte außer den Laufzeiten.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/c799270/docs/benchmarks/declarative-halting.md#transfer-auf-ungesehene-verzögerungen)

Gemeinsames Top-1-Training auf Verzögerung 4 und 16 wurde mit
drei Seeds und nach Nutzfolgen disjunkten Datensplits geprüft.
Ohne Positionshinweis gelang bei den vier ungesehenen
Verzögerungen insgesamt eine vollständige Kopie in 180 adaptiven
Testfällen. Mit einem Bias für beide trainierten Abstände gelangen
adaptiv 43 von 45 Kopien bei Verzögerung 4 und 3 von 45 bei 16.
Bei ungesehenen Abständen gelang in dieser Variante keine
vollständige Kopie. Die vorherige Transfer-Auswertung wurde
bis auf Laufzeiten unverändert reproduziert.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/9246f06/docs/benchmarks/declarative-halting.md#gemeinsames-training-auf-zwei-abrufabständen)

Der Schlüssel-Wert-Abruf ergänzt die positionsgestützten
Kopierexperimente um einen Inhaltsvergleich bei wechselnden
Positionen und zurückgehaltenen Wertzuordnungen. Dichte Attention
erreicht 396 von 720 Einzelabfragen und damit dieselbe Quote wie
die abfrageunabhängige Mehrheitsreferenz. Bei zwei Abfragen im
selben Kontext mit unterschiedlichen Zielwerten löst Attention
beide in 100 von 744 Paaren, das Delta-Gedächtnis in 85 und der
Backbone in 60. Bei umgekehrter Paarreihenfolge bleibt der
Attention-Wert bei 100. Die Mehrheit der Paare bleibt ungelöst.
[Versuch, Unit-Test und Rohdaten](https://github.com/SirGator/Nerva-Token/commit/1ea8e64)

Der typisierte Adapter `AssociationEvents` hält einen Schlüssel
bis zum passenden Wertereignis und erzeugt erst dann einen
Schreibzugriff auf den bestehenden assoziativen Speicher.
Abfragen lesen aus dem Speicher und lassen den wartenden Schlüssel
unverändert. Der Kompositionstest prüft fehlerhafte Ereignisse,
Session-Verzweigung und Reset im Token-Inferenzmodus. Für die
diskrete Ereigniswahl ist kein Pullback registriert.
[Framework-Adapter und Tests](https://github.com/SirGator/NERVA/commit/d0d65f8)

Die deterministische Abrufkontrolle nutzt explizite Ereignisrollen
und One-Hot-Schlüssel. Beide Schreibregeln lösen jeweils sämtliche
240 Einzelabfragen und 248 Abfragepaare auf beiden Testsplits.
Das isoliert den Speicherzugriff von der Aufgabe, Ereignisrollen
und geeignete Projektionen aus Daten zu lernen.
[Experiment und Rohdaten](https://github.com/SirGator/Nerva-Token/commit/f392498)

Der registrierte Pullback für `AssociationEvents` behandelt die
Ereigniswahl als fest und differenziert die numerischen Nutzwerte.
Ein späterer Lesefehler kann über den Matrixzustand und das
Wertereignis bis zum vorangegangenen Schlüsselereignis zurücklaufen.
Eine dazwischenliegende Abfrage reicht den Gradienten des
wartenden Schlüssels weiter. Der assoziative Speicher liefert auch
einen Retentionsgradienten pro Schreibzugriff. Für additive und
Delta-Schreibregeln stimmen die Nutzwertgradienten mit zentrierten
Differenzen überein. Segmentierte Wiederholung reproduziert die
Gradienten des vollständigen Tapes exakt.

Die Plan-Factories können den assoziativen Speicher mit einer
benannten, durch die Parametertabelle begrenzten Retention erzeugen.
Der Speicher verwendet denselben Pullback wie die direkte
Registrierung. Schreibzugriffe tragen zum gemeinsamen Parameter
bei, reine Abfragen erzeugen keinen Retentionsbeitrag. Der
Integrationstest verfolgt den Gradient durch zwei Schreibereignisse
und eine spätere Abfrage über Checkpoint-Grenzen hinweg, prüft
ihn gegen zentrierte Differenzen und führt ein SGD-Update über
die bestehende Parametertabelle aus. Der erneute Plan mit
aktualisierter Retention senkt den Testzielfunktionswert.

Der Mechanismus `AssociationProjection` bildet numerische
Ereignisnutzwerte linear auf die Schreib- und Leseports des
assoziativen Speichers ab. Schlüssel und Abfragen teilen eine
Matrix. Werte verwenden eine eigene Matrix. Die Plan-Factories
materialisieren beide Matrizen aus benannten Koeffizienten.
Der Kompositionstest verwendet zwei rechteckige Projektionen,
vergleicht alle Koeffizientengradienten mit zentrierten
Differenzen über Checkpoint-Grenzen und prüft ein gemeinsames
SGD-Update. Die Rollenwahl bleibt diskret und vorgegeben.

Der Abrufversuch trainiert Schlüssel- und Wertprojektionen sowie
Retention gemeinsam über den typisierten Delta-Speicherplan.
Bei vorgegebenen Ereignisrollen und vier Schlüsseldimensionen
löst der Plan alle 720 Testabfragen und 744 kontrastiven Paare
über drei Seeds, auch bei umgekehrter Paarreihenfolge. Zwei
Dimensionen lösen 499 Einzelabfragen und 274 Paare. Eine Dimension
löst 296 Einzelabfragen und zwei Paare. Der Wiederholungslauf
reproduzierte alle Werte exakt. Rollen und Eingabekodierung
bleiben vorgegeben.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/commit/074151a)

Lean beweist eine Kapazitätsgrenze für den exakten linearen
Abruf. Werden k beliebige unabhängige Skalarwerte linear in
einen Zustand der Breite d kodiert und daraus linear gelesen,
muss d mindestens k sein. Für additive Schreibvorgänge ohne
Vergessen entspricht der Abruf bei gemeinsam genutzten
Schlüssel- und Abfragevektoren der Anwendung ihrer Gram-Matrix.
Orthonormale Schlüssel ermöglichen unter diesen Annahmen exakten
Abruf. Die Schranke betrifft beliebige reelle Zuweisungen. Sie sagt
keine Trefferquote für endliche Klassifikationsaufgaben oder
nichtlineare Speicher voraus. `lake build Token` war erfolgreich.
[Lean-Beweise](https://github.com/SirGator/NERVA_Math/commit/d719ff8)

Die Kapazitätsschranke ist jetzt auch für die normalisierte
Delta-Regel formal hergeleitet. Bei festen Schlüsselprojektionen,
fester Retention und fester Schreibreihenfolge ist der Zustand
nach beliebig vielen Schreibvorgängen linear in den
geschriebenen Skalarwerten. Ein linearer Readout kann daher
k unabhängige reelle Werte nur bei mindestens k
Schlüsseldimensionen exakt wiederherstellen. Der Beweis setzt
einen Nullzustand voraus und betrifft exakte Rekonstruktion.
Die endliche Klassifikationsaufgabe bleibt separat durch den
Abrufversuch belegt. `lake build Token` war erfolgreich.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/43f3f0f)

Der Abrufversuch mit einer expliziten Überschreibung vergleicht
additive und Delta-Schreibregeln bei gleichem Parameter-,
Zustands- und Datenbudget. Beide Regeln lösen auf den Testdaten
alle 360 Abfragen nach dem neuen Wert und alle 1.080 Abfragen
nach unveränderten Werten je Reihenfolge. Die Delta-Regel senkt
den mittleren quadratischen Testfehler von 0,03211 auf 0,00389.
Die Ereignisrollen sind vorgegeben. Ein Wiederholungslauf
reproduzierte sämtliche Rohdaten exakt.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/commit/9716cdc)

Lean beweist die Wirkung wiederholter Schreibzugriffe auf einen
festen Schlüssel. Bei Retention eins multipliziert jeder
Delta-Write den Restfehler am Schlüssel mit
`1 / (1 + ‖key‖²)`. Additive Writes mit Retention eins
erhalten dagegen die Differenz zwischen zwei anfänglichen
Abrufwerten. Bei einem orthogonalen Abfrageschlüssel wirkt
nach k Delta-Writes nur der gemeinsame Retentionsfaktor
`r^k`. Die Sätze gelten für feste Schlüssel und reelle
Arithmetik. `lake build Token` war erfolgreich.
[Lean-Beweise](https://github.com/SirGator/NERVA_Math/commit/924f01c)

Die auf eine Überschreibung trainierten Modelle wurden ohne
Nachtraining mit zwei, vier und acht Wiederholungen des neuen
Werts geprüft. Bei acht Writes behält Delta alle 1.080 Treffer
auf unveränderten Schlüsseln. Die additive Regel erreicht dort
372. Beide Regeln treffen bei allen 360 Abfragen nach dem neuen
Wert. Der quadratische Fehler steigt schon beim zweiten Write,
bevor Treffer verloren gehen. Die Retentionen wurden je Regel
gelernt. Der Versuch vergleicht somit die trainierten Systeme.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/commit/0a30145)

### Mathematisch geführte Architektursuche

Für Sensory und Token ist eine gemeinsame Suche über parametrisierte
Zustandsübergänge `X(t+1) = Fθ(X(t), I(t))` vorgesehen.
Kontextzustände, Netzwerkparameter und strukturverändernde
Lernübergänge müssen jeweils in den Voraussetzungen des betrachteten
Modells auftauchen. Die gewünschte Fähigkeit wird als prüfbare
Eigenschaft formuliert. Die Suche verwendet notwendige Bedingungen,
um Kandidaten auszuschließen, und hinreichende Bedingungen, um
Konfigurationen zu zertifizieren. Das Scheitern eines hinreichenden
Tests allein lässt die Eigenschaft offen. Planvalidierung,
Experimente und Pareto-Auswahl bleiben in der vorhandenen
Framework-Suche. Solver und Intervallarithmetik sind als weitere
Auswertungsverfahren vorgesehen.

Der erste durchgängige Fall ist der skalare Übergang
`x(t+1) = (1 + e − h) x(t)`. Lean beweist, dass die strikte
Kontraktion genau bei `e < h < e + 2` vorliegt. Für ganzzahlige
Ticks mit positiver Skala `s` ergibt sich das inklusive Intervall
`[e + 1, e + 2s − 1]`. Rust schneidet dieses Intervall vor der
Simulation mit dem Suchbereich. Der Regressionstest gleicht die
Intervalle mit direkter Ganzzahlarithmetik ab und umfasst
Randfälle von `i64`. Das Beispiel auf einem Raster mit 1.089
Kombinationen lässt 375 zu und schließt 714 vorab aus. Die Simulation
prüft die verbleibenden Paare für drei Startwerte über 32 Schritte.
`lake build Token` und die drei Tests der Architektursuche bestanden.
Die Aussage gilt für das skalare Modell ohne Eingabe.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/63ad1fe)

Für gekoppelte lineare Zustände prüft Rust ganze
Koeffizientenintervalle. Pro Matrixzeile summiert es die jeweils
größeren Beträge der Intervallgrenzen. Liegt das Zeilenmaximum
unter eins, zertifiziert es die gesamte Familie. Lean beweist
aus dieser Schranke den geometrischen Zustandsabfall, auch wenn
die Matrix innerhalb derselben Intervalle zwischen Schritten
wechselt. Der Rust-Test wechselt durch alle 16 Eckmatrizen eines
gekoppelten Beispiels und prüft das Zertifikat mit Faktor 0,75.
Eine stabile nilpotente Matrix erhält bewusst das Ergebnis
`Inconclusive`, da die Schranke nur hinreichend ist. Leere
Intervalle werden als ungültig gemeldet. Die Aussage gilt für
homogene lineare Zustandsübergänge. `lake build Token` und die
vier Tests der Architektursuche bestanden.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/ed2f13d)

Der erste integrierte Token-Pilot im neuen Größenbereich verfügt
über 146.014 Koeffizienten in Synapsen, Embedding und Readout.
Er wurde für 512 Updates auf englischer technischer Prosa
trainiert, exportiert, erneut geladen und auf zwei Testprompts
zur freien Generierung eingesetzt. Der Validierungsverlust sank
von 5,903842 auf 2,722474 Nats pro Zeichen. Der Testverlust von
2,671691 liegt über der Bigramm-Referenz von 2,555242. Die
Generierungsbeispiele sind noch kaum lesbar. Die Ergebnisse
umfassen einen Seed und getrennte, fachlich verwandte Dokumente.
[Trainingslauf und Reproduktion](https://github.com/SirGator/Nerva-Token/blob/a06e8e6/docs/benchmarks/text-pilot.md)

Der gepaarte CPU-Vergleich verwendet drei Seeds, fast gleiche
Parameterzahlen und dieselben 24.576 Trainingsvorhersagen je Seed.
Der kleine Transformer erreicht im Mittel 2,6929 Nats pro
Testzeichen gegenüber 2,8595 für NERVA. Die Bigramm-Referenz
liegt in diesem Protokoll bei 2,5552. Der Test trennt die
Dokumente, verwendet aber dasselbe Fachgebiet. Der Vergleich
der frei erzeugten Ausgaben und längere Trainingsbudgets
stehen aus.
[Vergleich und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/3030e43/docs/benchmarks/text-pilot.md#gepaarter-vergleich-mit-einem-kleinen-transformer)

Für den Sensory-Strang steht der bestehende Baby-0-Pfad mit
Offline-Debian, nativer Lernruntime, Wiederaufnahme und
gepaarten eingefrorenen und zufälligen Kontrollarmen bereit.
Baby-1 dokumentiert lokale Handlungs-Wirkungs-Lernbefunde in
der Miniwelt. Der Fähigkeitstransfer in einer länger laufenden
Debian-Sitzung bleibt ein eigener Nachweis.
[VM-Versuchsaufbau](https://github.com/SirGator/NERVA_Modell/blob/ca44e50/research/baby0/README.md)
[Baby-1-Messungen](https://github.com/SirGator/NERVA_Modell/blob/ca44e50/research/LR-0090-H.md)

Baby-0 wurde mit dem aktuellen Framework aus getrennten Checkouts
gebaut und in der Offline-Debian-VM gestartet. Der lernende,
eingefrorene und zufällige Arm absolvierten je 60 Schritte mit
Wiederaufnahme nach Schritt 30. Alle drei Journale bestanden das
Audit. Nur der lernende Arm meldete Gewichtsänderungen und
Wachstum. Die ausgelösten Funktionen zeigen in dieser kurzen
Sitzung keinen Vorteil des lernenden Arms gegenüber den Kontrollen.
[Versuch und Auditdaten](benchmarks/baby0-integration.md)

Der längere gepaarte Textlauf mit Seed 17 vergleicht 1.024
Updates und 98.304 Vorhersagen je Modell. NERVA erreicht am
Ende 2,4759 Nats pro Validierungszeichen gegenüber 2,5779 beim
Transformer. Auf dem getrennten Testdokument liegt NERVA bei
2,7480, der Transformer bei 2,6506 und das Bigramm bei 2,5552.
Bei beiden Testprompts fallen beide Modelle mit Greedy-Decoding
in kurze Wiederholungen. Die Verbesserung des
Validierungswerts reicht damit in diesem Lauf weder für einen
Testvorteil noch für lesbare freie Fortsetzungen.
[Messwerte und Generierungsproben](https://github.com/SirGator/Nerva-Token/blob/c95b1e9/docs/benchmarks/text-pilot.md#längerer-gepaarter-lauf-und-freie-fortsetzungen)

Der Token-Textpilot verwendet optional Nucleus-Sampling und eine
Wiederholungsstrafe. Bei festem Modell und vier Testprompts fallen
die wiederholten Zeichen-Vierergruppen von 228 bei Greedy auf
20 mit Temperatursampling und auf fünf mit Nucleus und Strafe.
Die Ausgaben bleiben kaum lesbar. Das grenzt die Wiederholung
als Decoderproblem ein, während der Aufbau zusammenhängender
Ausgaben weiterhin eine bessere Modellqualität erfordert.
[Versuch und vollständige Ausgaben](https://github.com/SirGator/Nerva-Token/blob/b36819e/docs/benchmarks/text-pilot.md#decodierung-mit-festen-gewichten)

Der Token-Textpilot trainiert nun auch über mehrere separate
Dokumente. Bei unveränderten 1.024 Updates und denselben
Testfenstern sinkt der NERVA-Testverlust mit fünf englischen
Fachdokumenten von 2,7480 auf 2,5487. Im selben Lauf erreicht der
Transformer 2,6205 und das Bigramm 2,4964. Die Greedy-Ausgaben
bleiben repetitiv. Der Befund stammt aus einem Seed und einem
Fachgebiet. Ein Test prüft, dass Trainingsfenster keine
Dokumentgrenzen überschreiten.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/798330c/docs/benchmarks/text-pilot.md#mehr-trainingsdokumente-bei-festem-budget)

Die beiden exportierten Modelle aus dem Ein- und
Fünf-Dokument-Lauf wurden ohne Nachtraining auf drei vollständigen
Testdokumenten mit 15.015 Zeichenübergängen geprüft. Der gewichtete
Verlust sinkt mit fünf Trainingsdokumenten von 2,7810 auf 2,7001.
Auf zwei Dokumenten verbessert er sich, auf dem dritten bleibt
er praktisch gleich. Die Top-1-Treffer steigen von 4.104 auf 4.117.
Der Auswertungsmodus deckt alle Übergänge inklusive des letzten
Teilfensters ab. Die Prüfung umfasst denselben Seed und konstante
Fensterlängen von höchstens 24 Vorhersagen.
[Auswertung und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/dab1489/docs/benchmarks/text-pilot.md#auswertung-ganzer-dokumente)

Die getrennt gespeicherten Baby-0-Arme liefen nach erneuter
Wiederaufnahme bis Schritt 600 weiter. Alle drei vollständigen
Journale bestanden das Audit. Der lernende Arm zeigte
429.320 Gewichtsänderungen und 104 Funktionsauslösungen über
drei Funktionen. Der eingefrorene Arm erreichte 96 über vier,
der Zufallsarm 79 über sieben. Im lernenden Arm entfielen 73
Auslösungen auf Blättern. Diese Konzentration zeigt eine
Verhaltensdifferenz, während gezielter Fähigkeitstransfer
weiterhin offen ist.
[Versuch und Auditdaten](benchmarks/baby0-integration.md#fortsetzung-bis-schritt-600)

Der Fünf-Dokumente-Lauf wurde mit zwei weiteren Seeds repliziert.
Bei denselben 1.024 Updates liegt NERVA in allen drei Seeds auf
dem Testpräfix vor dem kleinen Transformer. Die Mittelwerte
betragen 2,5591 gegenüber 2,5984 Nats pro Zeichen. Das Bigramm
liegt bei 2,4964. Die vollständige Dokumentauswertung umfasst
15.015 Vorhersagen je Seed für die exportierten NERVA-Modelle.
Die freien Greedy-Proben der replizierten Läufe bleiben
repetitiv. Der Vorteil beim Testpräfix belegt damit keine
lesbare Textgenerierung.
[Protokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/9747ac6/docs/benchmarks/text-pilot.md#wiederholung-des-fünf-dokumente-laufs)

Die Referenzmodelle wurden auf denselben vollständigen
Testdokumenten ausgewertet. Das erneute Transformer-Training
reproduziert die gekürzten Testwerte aller drei Seeds. Auf
15.015 vollständigen Vorhersagen je Seed ergibt sich im
Mittel 2,6856 für NERVA, 2,6464 für den Transformer und
2,5561 für das Bigramm. Die Rangfolge vom ursprünglichen
Testpräfix kehrt sich schon auf dem vollständigen ersten
Testdokument bei allen Seeds um. Der Präfixvorteil
generalisiert in diesem Protokoll nicht auf ganze Dokumente.
[Vergleich und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/43ec079/docs/benchmarks/text-pilot.md#transformer-und-bigramm-auf-vollständigen-dokumenten)

Der Token-Pilot prüft 48 statt 24 Vorhersagen je
Trainingsfenster bei gleichem Zeichenbudget und halbierter
Batchbreite. Bei Seed 17 steigt der NERVA-Verlust auf den
vollständigen Testdokumenten von 2,7001 auf 2,8453 und
beim Transformer von 2,6607 auf 2,6739. Die Testfenster
bleiben bei beiden Trainingsvarianten gleich. Längere
Trainingssequenzen verbessern die kurze Auswertung unter
diesen Bedingungen nicht.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/HEAD/docs/benchmarks/text-pilot.md#längere-trainingsfenster-bei-gleicher-vorhersagezahl)

Bei fester Modellkonfiguration wählt das vollständige
Validierungsdokument für alle drei Seeds dieselbe Mischung
aus NERVA- und Bigramm-Wahrscheinlichkeiten mit NERVA-Anteil 0,5.
Auf 15.015 Testvorhersagen je Seed erreicht sie im Mittel
2,4705 Nats pro Zeichen gegenüber 2,5561 beim Bigramm und
2,6856 bei NERVA allein. Die Verbesserung ist auf allen drei
Testdokumenten sichtbar. Die Messung betrifft vorgegebenen
Kontext. Lesbare freie Generierung bleibt separat zu prüfen.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/HEAD/docs/benchmarks/text-pilot.md#mischung-mit-der-bigramm-referenz)

Die validierte Bigramm-Mischung ist auch frei generativ
ausgeführt. Auf vier Testprompts und drei Seeds bleiben
die Greedy-Schleifen bestehen. Sampling reduziert
wiederholte Vierergruppen gegenüber reinem NERVA von
45 auf 15 bei 1.500 Gruppen. Gleichzeitig sinkt der
Anteil bekannter vollständiger Wörter von 39 von 220 auf
30 von 207. Der niedrigere Testverlust unter vorgegebenem
Kontext überträgt sich in diesen Proben somit nicht auf
zusammenhängende freie Ausgaben.
[Fortsetzungen und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/d8a475e/docs/benchmarks/text-pilot.md#freie-fortsetzungen-mit-der-bigramm-mischung)

Eine Änderung der Backbone-Lernrate von 0,0001 auf 0,001
senkt bei identischer Initialisierung und gleichem
Textbudget den NERVA-Verlust von 2,7001 auf 2,5915 über
15.015 vollständige Testvorhersagen. Der Transformer liegt
bei 2,6607 und das Bigramm bei 2,5561. Der Konstruktor
erlaubt getrennte AdamW-Raten für Backbone und Readout.
Der Test bestätigt gleiche Initialvorhersagen und
unterschiedliche Gewichtsänderungen nach dem Training.
Die freie Greedy-Ausgabe bleibt repetitiv. Der Befund
stammt aus einem Seed.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/HEAD/docs/benchmarks/text-pilot.md#lernrate-des-backbones)

Die Wiederholung mit Seeds 17, 37 und 91 bestätigt die
Verbesserung auf allen drei Seeds. Der mittlere Testverlust
sinkt von 2,6856 auf 2,5904 Nats pro Zeichen. Die Referenzen
liegen bei 2,6464 (Transformer) und 2,5561 (Bigramm).
Kurze Greedy-Fortsetzungen bleiben repetitiv. Der
nächste Token-Meilenstein bleibt messbare freie
Textgenerierung auf unbekannten Prompts.
[Versuchsprotokoll und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/78a065d/docs/benchmarks/text-pilot.md#wiederholung-der-lernratenänderung)

Die freie Generierung wurde mit beiden Lernraten auf sieben
Testprompts verglichen, darunter drei neue Dokumentpräfixe.
Auf diesen neuen Prompts sinken beim Sampling aus reinem
NERVA die wiederholten Vierergruppen von 33 auf 2 von 1.125.
Der Anteil bekannter Wörter fällt von 33/172 auf 17/145.
Greedy bleibt repetitiv. Bei der validierungsbasierten
Bigramm-Mischung steigt der mittlere Testverlust mit der
höheren Rate von 2,4705 auf 2,4769 Nats pro Zeichen.
Die Befunde trennen die Auswahl nach Testverlust von der
Bewertung freier Generierung.
[Versuchsprotokoll und Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/57748f5/docs/benchmarks/text-pilot.md#freie-fortsetzungen-nach-der-lernratenänderung)

Die Decoderwahl auf acht Validierungsprompts bevorzugt
Temperatur-Sampling vor Nucleus und Nucleus mit
Wiederholungsabschlag. Auf neun getrennten Testprompts und drei
Modellseeds reduziert der Abschlag die Zahl wiederholter
Vierergruppen von 39 auf 6 von 1.647 gegenüber der gewählten
Variante. Der Anteil verschiedener bekannter Wörter fällt
von 37/244 auf 26/209. Wortfragmente bleiben häufig.
Ein vollständiger Wiederholungslauf reproduzierte alle
Fortsetzungen und Kennzahlen bytegenau.
[Decoderversuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/364a5c0/docs/benchmarks/text-pilot.md#decoderwahl-auf-getrennten-dokumenten)

Der Token-Pilot trainiert bei unverändertem Updatebudget über
drei Seeds auf zwölf statt fünf englischen Fachdokumenten.
Der mittlere vollständige Testverlust sinkt von 2,5904 auf
2,5323 Nats pro Zeichen. Die Referenzen auf dem größeren
Korpus erreichen 2,6348 (Transformer) und 2,5326 (Bigramm).
Der Validierungsverlust steigt von 2,4412 auf 2,4674.
Auf neun festen Testprompts steigt der Anteil verschiedener
bekannter Wörter beim Sampling von 37/244 auf 46/183.
Wiederholte Vierergruppen nehmen von 39 auf 109 von 1.647 zu.
Zusammenhängende freie Generierung bleibt offen.
[Trainingsvergleich und Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/e9056fd/docs/benchmarks/text-pilot.md#zwölf-trainingsdokumente-bei-festem-updatebudget)

Auf denselben zwölf Trainingsdokumenten sinkt der mittlere
NERVA-Testverlust bei 2.048 statt 1.024 Updates von 2,5323
auf 2,4833 Nats pro Zeichen. Bei gleichem Updatebudget
erreichen Transformer und Bigramm 2,6022 und 2,5326.
Die Trainings- und Validierungsprotokolle der ersten 1.024
Updates wurden je Seed exakt reproduziert. Auf den neun
festen Prompts sinken wiederholte Vierergruppen von 109
auf 31 von 1.647, während der Anteil verschiedener
bekannter Wörter von 25,1 % auf 23,9 % fällt.
Die Fortsetzungen enthalten weiterhin Wortfragmente.
[Budgetvergleich und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/e3a73ad/docs/benchmarks/text-pilot.md#doppelte-updatezahl-auf-dem-zwölf-dokumente-korpus)

Baby-0 erreichte in der Offline-Debian-VM bei zwei Modellseeds
und je drei Kontrollarmen 1.200 Schritte. Alle sechs Journale
bestanden das Audit mit je elf Checkpoints und drei
Wiederaufnahmen. Die lernenden Arme nutzten bei beiden Seeds
mehr Gastaktionen als die jeweiligen Zufallskontrollen,
verteilt auf weniger verschiedene Funktionen. Die Schwerpunkte
waren Blättern beziehungsweise Farbe und Zählen. Die
Versuchsumgebung enthält keine vorgegebene Aufgabe, daher
bleibt gezielter Fähigkeitstransfer offen.
[Versuch und Auditdaten](benchmarks/baby0-integration.md#zwei-modellseeds-bis-schritt-1200)

Für Baby-0 ergänzt die effektive Funktionsvielfalt die Zahl
der Gastaktionen. Lean beweist die Grenzen eins und Anzahl
beobachteter Funktionen für Fenster mit Auslösungen sowie
die Invarianz bei proportionaler Skalierung der Zähler.
Bei beiden Modellseeds und in beiden 600-Schritt-Fenstern
liegt der lernende Arm unter den Kontrollen. Für den
Transfervergleich bleiben eine vorab festgelegte Zielfunktion
und gepaarte neue Ausgangssituationen erforderlich.
[Formalisierung und Auswertung](benchmarks/baby0-integration.md#effektive-funktionsvielfalt)

Der Token-Textpilot unterstützt Subword-Tokenisierung per
Byte-Pair-Regeln aus den Trainingsdokumenten. Die Modellarchive
speichern die Merge-Regeln. Ein Integrationstest mit 64 Regeln
komprimiert 82.301 Trainingszeichen zu 51.692 Tokens,
trainiert das Modell, lädt den Export und generiert freie
Fortsetzungen. Ein bestehender Zeichenexport reproduziert
den früheren Dokumentverlust. Der Vorteil für die
Textqualität bleibt experimentell zu prüfen, mit vergleichbaren
Budgets und gemeinsamem Maßstab auf Zeichenebene.
[Implementierung und Pilot](https://github.com/SirGator/Nerva-Token/blob/64995ed/docs/benchmarks/text-pilot.md#subword-pilot)

Der Zeichen- und Subword-Pilot mit 32 Merge-Regeln wurden
bei 2.048 Updates und drei Seeds auf denselben 15.015
vorhergesagten Testzeichen verglichen. NERVA erreicht mit
Subwords 2,3423 statt 2,4833 Nats pro Zeichen. Das
Subword-Bigramm liegt bei 2,2787. Das NERVA-Vokabular
und die Modellgröße steigen im selben Versuch. Auf neun
Testprompts fallen bei gleicher dekodierter Länge die
Wortschatztreffer von 65/272 auf 46/220. Wiederholte
Zeichen-Vierergruppen steigen von 31 auf 86 von 1.647.
Zusammenhängende freie Textgenerierung bleibt offen.
[Subword-Vergleich und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/0fbe979/docs/benchmarks/text-pilot.md#zeichenmodell-und-32-subword-regeln-bei-2048-updates)

Der Token-Textpilot trainiert optional individuelle
Zustandsfaktoren für 3.072 kontinuierliche Neuronen.
Über drei Seeds sinkt der mittlere Validierungsverlust
von 2,4674 auf 2,4134 Nats pro Zeichen. Der vollständige
Testverlust ändert sich von 2,5323 auf 2,5312 und
verbessert sich nur bei einem Seed. Auf neun festen
Testprompts fallen wiederholte Vierergruppen von 109
auf 62 von 1.647 und verschiedene bekannte Wörter
von 46/183 auf 28/181. Der Export lädt die gelernten
Offsets und reproduziert den Präfixverlust exakt.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/03b22a7/docs/benchmarks/text-pilot.md#lernbare-zustandsfaktoren-auf-dem-zwölf-dokumente-korpus)

Der Token-Textpilot prüft mit `--probe-memory` den
deklarativen Mehrskalen-Readout auf eingefrorenen Modellen.
Der Gedächtnisanteil wird auf dem vollständigen
Validierungsdokument gewählt. Auf 15.015 Testvorhersagen
je Seed sinkt der mittlere Verlust für drei Seeds von
2,483342 auf 2,479126 Nats pro Zeichen. Bei einem Anteil
von 0,35 steigt der Validierungsverlust für alle Seeds.
Die Messung betrifft vorgegebenen Kontext und begrenzte
Fenster. Freie Generierung mit Mehrskalen-Readout bleibt
offen.
[Mehrskalen-Probe und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/e0916b2/docs/benchmarks/text-pilot.md#mehrskalen-gedächtnis-auf-eingefrorenen-textmodellen)

Der deklarative Token-Plan unterstützt Sampling mit
frischem Kontext je Anfrage und getrenntem Sampling-Zufallsstrom.
Bei neun Testprompts, drei Modellseeds und drei Sampling-Seeds
verringert das validierungsgewählte Mehrskalen-Gedächtnis
wiederholte Zeichen-Vierergruppen von 134 auf 88 von 4.941.
Der Anteil verschiedener bekannter Wörter fällt von
133/807 auf 111/783. Ein Wiederholungslauf reproduzierte
alle Fortsetzungen und Kennzahlen bytegenau. Lesbare,
zusammenhängende Generierung bleibt offen.
[Implementierung und Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/171285c/docs/benchmarks/text-pilot.md#freies-sampling-mit-mehrskalen-gedächtnis)

Der Token-Pilot trainiert über `--fit-memory` Backbone und
Mehrskalen-Readout gemeinsam nach und lädt den gespeicherten
Readout für freies Sampling. Nach 256 zusätzlichen Updates
liegt der mittlere Testverlust bei 2,500654 gegenüber
2,506544 Nats pro Zeichen im gleich lange nachtrainierten
Backbone. Beide liegen über ihren eingefrorenen Ausgangswerten.
Bei zwei Seeds erreicht die langsame Skala Retention 1 und
nimmt aus dem frischen Nullzustand kein neues Signal auf.
Die Wiederholungszahl in freien Fortsetzungen steigt beim
nachtrainierten Mehrskalen-Arm gegenüber der nachtrainierten
Kontrolle von 193 auf 347 von 4.941.
[Nachtraining, Export und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/df27a6e/docs/benchmarks/text-pilot.md#gemeinsames-nachtraining-mit-mehrskalen-gedächtnis)

Eine getrennte Lernrate von 0,01 für die beiden
Retentionsparameter hält in den drei Nachtrainingsläufen
auch die langsame Skala unter eins. Gegenüber Rate 0,1
steigt der mittlere Testverlust von 2,500654 auf 2,528441
Nats pro Zeichen. Wiederholte Zeichen-Vierergruppen nehmen
im Mittel ab, der Anteil verschiedener bekannter Wörter
fällt von 17,2 % auf 15,5 %. Lean beweist die endliche
Antwortschranke `(1 - r^n) B` für eine bei null gestartete
Skala und zeigt, dass konstanter Eingang sie erreicht.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/68843a0/docs/benchmarks/text-pilot.md#kleinere-lernrate-für-die-retentionsparameter) ·
[Lean-Beweise](https://github.com/SirGator/NERVA_Math/blob/e0aa853/Token/Memory/Diagonal.lean)

Baby-0 wurde aus vier gepaarten Cursorpositionen in
Offline-Gästen geprüft. Nach 60 Schritten hatten lernende
Checkpoints in 1/4 Proben die vorab festgelegte
Gastfunktion ausgelöst. Frische und eingefrorene Modelle
erreichten je 2/4, Zufall 1/4. Gastzustand, Startbild und
Cursorposition waren innerhalb jeder Vierergruppe identisch.
Das Ziel diente der Auswertung und wurde dem Modell nicht
als Input übergeben. Die Proben zeigen keinen Vorteil für
die lernenden Checkpoints bei dieser Positionsänderung.
Die Auswertung prüft die vier Arme je Start und
rekonstruiert den veröffentlichten Bericht bytegleich
aus den 16 Gastproben.
[Versuch, Kontrollen und Prüfsummen](benchmarks/baby0-integration.md#zielauslösung-nach-kontrollierter-cursorverschiebung)

Der Token-Prosapilot trainiert auf 861.851 Zeichen aus
drei Gutenberg-Büchern und prüft auf zwei Ausschnitten
aus Büchern anderer Autoren. Bei 2.048 Updates und drei
Seeds erreicht NERVA im Mittel 2,2451 Nats pro Zeichen,
der angepasste Transformer 2,3955 und das Bigramm 2,3283.
Die vorhandenen NERVA-Modelle aus dem Fachdokumente-Lauf
liegen auf demselben Prosatest bei 2,5406. Auf zehn
unbekannten Prompts steigt der Anteil verschiedener
bekannter Wörter beim Prosatraining von 220/874 auf
361/1.123. Wiederholte Zeichen-Vierergruppen nehmen von
171 auf 313 von 5.490 zu. Der Pilot trennt Bücher nach
Split und enthält Prüfsummen der Aufbereitung.
[Prosaversuch, Korpusmanifest und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/13d9152/docs/benchmarks/text-pilot.md#englischer-prosapilot-mit-getrennten-büchern)

Der Token-Textpilot setzt das Training aus einem
Optimizer-Checkpoint fort. Ein geteilter 32-Update-Lauf
reproduziert den durchgehenden Lauf bis auf die Bytes
beider Modellarchive. Auf dem Prosakorpus ergibt die
Fortsetzung von 2.048 auf 4.096 Updates über drei Seeds
2,1988 statt 2,2451 Nats pro Zeichen. Bei 4.096 Updates
liegen Transformer und Bigramm bei 2,3661 und 2,3283.
Die Sampling-Proben enthalten mehr verschiedene bekannte
Wörter (427/1.119 statt 361/1.123) und weniger wiederholte
Vierergruppen (187 statt 313 von 5.490). Wortfragmente
bleiben sichtbar.
[Wiederaufnahme und Prosamessung](https://github.com/SirGator/Nerva-Token/blob/e127919/docs/benchmarks/text-pilot.md#prosatraining-aus-dem-checkpoint-fortsetzen)

Mit 128 Subword-Regeln auf dem Prosakorpus sinkt der mittlere
NERVA-Testverlust bei 2.048 Updates von 2,2451 auf 2,0502 Nats
pro Zeichen. Das Subword-Bigramm erreicht 1,8981. Auf
denselben zehn Prompts und bei gleicher dekodierter Länge
steigt der Anteil verschiedener bekannter Wörter von 32,1 %
auf 62,3 %, während wiederholte Zeichen-Vierergruppen von
313 auf 174 von 5.490 sinken. Das Subword-Modell besitzt
342.878 Koeffizienten gegenüber 146.014 beim Zeichenmodell.
Der neue Auswertungsmodus gibt die tatsächlich
vorhergesagten Zeichen sowie den Verlust pro Zeichen aus.
[Prosaversuch, Testverluste und Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/f5bdbe7/docs/benchmarks/text-pilot.md#128-subword-regeln-auf-dem-prosakorpus)

Der Prosavergleich verwendet zusätzlich 128 Subword-Regeln
mit 1.306 Neuronen und 145.969 Koeffizienten. Das
Zeichenmodell hat 146.014 Koeffizienten. Bei 2.048 Updates
erzielt das kleinere Subword-Modell 2,0049 Nats pro
Testzeichen gegenüber 2,2451 für Zeichen. Der angepasste
Subword-Transformer erreicht 2,0370 und das
Subword-Bigramm 1,8981. Auf zehn festen Prompts steigt der
Anteil verschiedener bekannter Wörter gegenüber Zeichen
von 32,1 % auf 59,7 %. Wiederholte Vierergruppen
sinken von 313 auf 170 von 5.490. Graphgröße und
Zeichenmenge pro Kontext unterscheiden sich weiterhin.
[Parametervergleich und Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/203dfcf/docs/benchmarks/text-pilot.md#subwords-bei-ähnlicher-parameterzahl)

Die fortgesetzten Subword-Modelle mit 1.306 Neuronen
erreichen nach 4.096 Updates im Mittel 1,9799 statt
2,0049 Nats pro Testzeichen. Transformer und Bigramm
erreichen 1,9984 und 1,8981. Auf den zehn bisherigen
Prompts sinken Wiederholungen von 170 auf 120 von
5.490 Vierergruppen. Der Anteil verschiedener bekannter
Wörter steigt leicht von 648/1.085 auf 660/1.093.
Auf 24 neuen Prompts trifft keines der beiden
Trainingsbudgets das Buchwort in je 216 gesampelten
Fortsetzungen. Ein exakter Worttreffer ist eine
strengere, separate Kennzahl als Wortschatztreffer.
[Verluste, Fortsetzungen und Trefferprüfung](https://github.com/SirGator/Nerva-Token/blob/5dd0c7e/docs/benchmarks/text-pilot.md#kleines-subword-modell-nach-4096-updates)

Der Token-Pilot kann Suffixverluste bei separat tokenisiertem
Prompt messen. Auf 24 Prosaprompts und drei Modellseeds
bewertet NERVA das Buchwort in 39/72 Fällen besser als
eine nach Zeichenlänge, Tokenzahl und Trainingshäufigkeit
gewählte Alternative. Wird das letzte Prompt-Leerzeichen
dem Suffix zugerechnet, sind es 43/72. Freies Sampling
aus den gekürzten Prompts trifft 3/216 Buchwörter gegenüber
0/216 mit abschließendem Leerzeichen. Alle 288 Suffixwerte
wurden exakt reproduziert. Das Ergebnis grenzt den Einfluss
der Subword-Grenze ein. Freie zusammenhängende Generierung
bleibt offen.
[Wortpaare, Auswertung und Sampling](https://github.com/SirGator/Nerva-Token/blob/39dc2ca/docs/benchmarks/text-pilot.md#wortbewertung-an-der-subword-grenze)

Die neue Sampling-Variante erhält ein abschließendes
Prompt-Leerzeichen, indem der erste gezogene Subword-Token
mit diesem Zeichen beginnen muss. Auf 24 Prosaprompts mit
drei Modell- und drei Sampling-Seeds trifft sie 3/216
Buchwörter, ebenso viele wie das Entfernen des Leerzeichens.
Reguläres Sampling mit Leerzeichen im Prompt trifft 0/216.
Die Präfixbedingung ergibt 248 wiederholte Vierergruppen
gegenüber 257 und 276 in den beiden Kontrollen. Der
Anteil bekannter verschiedener Wörter ist etwas niedriger.
[Implementierung und Messwerte](https://github.com/SirGator/Nerva-Token/blob/65a02c9/docs/benchmarks/text-pilot.md#leerzeichen-am-promptende-beim-sampling-erhalten)

Der kompakte Subword-Pilot vergleicht 24 und 48 Vorhersagen
je Trainingsfenster bei gleichbleibenden 96 Vorhersagen
pro Update. Bei festem Testfenster 24 steigt der
mittlere NERVA-Testverlust von 2,0049 auf 2,0091 Nats pro
Zeichen. Das kürzere Training liegt auch bei Testfenster
48 im Mittel vorn (2,0030 gegenüber 2,0077). Eine längere
Auswertung allein senkt den Testverlust aller sechs
Archive geringfügig. Beim Sampling steigt der Anteil
verschiedener bekannter Wörter mit längeren
Trainingsfenstern von 59,7 % auf 63,5 %. Beide Varianten
erreichen 1/216 exakte erste Buchwörter.
[Kontextvergleich und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/0eb21a4/docs/benchmarks/text-pilot.md#doppelte-kontextlänge-im-subword-training)

Die trainierten Prosamodelle wurden auf dem gepackten
CPU- und CUDA-Inferenzpfad mit bis zu 64 Fenstern je
Aufruf verglichen. Über beide Archive und alle
Packbreiten stimmen die Trefferzahlen überein. Die
maximale Fensterverlust-Abweichung liegt bei
0,000000954. Bei Packbreite 16 erreicht die RTX 3060
für das Subword-Modell 3.322 Tokens/s gegenüber
3.243 auf der CPU. Bei Packbreite eins ist die CPU bei
beiden Archiven schneller. Der Benchmark umfasst
vorgegebenen Kontext.
[Benchmark und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/9c8d3fa/docs/benchmarks/text-pilot.md#cpu--und-cuda-inferenz-auf-trainierter-prosa)

Der CUDA-Benchmark umfasst jetzt freie Greedy-Generierung
auf den trainierten Prosaarchiven. CPU und GPU erzeugen
bei Packbreite 1, 4 und 16 pro Archiv jeweils exakt
dieselben 512 neuen Tokens aus 16 Prompts. Beim
Subword-Modell erreicht CUDA bei Packbreite 16
2.447 Tokens/s gegenüber 2.397 auf der CPU. Bei
Packbreite eins ist die CPU bei beiden Archiven schneller.
[Greedy-Benchmark und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/2e971b9/docs/benchmarks/text-pilot.md#freie-greedy-generierung-auf-cpu-und-cuda)

Die INT8-Exporte wurden auf den drei kompakten trainierten
Subword-Modellen verglichen. Der kombinierte Export ist
16,97 % kleiner und erhöht den mittleren Testverlust von
1,979851 auf 1,980650 Nats pro Zeichen. Bei Greedy
reproduziert der kombinierte Export 18/30 Fortsetzungen
über 64 Zeichen gegenüber 28/30 bei alleiniger
Quantisierung von Embedding und Readout. Der kombinierte
Export erreicht im gepackten Lauf bei 16 Prompts auf CPU
und CUDA rund 20 % weniger Tokens pro Sekunde als FP32.
CPU und CUDA erzeugen je Format dieselben Tokenfolgen.
[Archivgrößen, Testverluste und Inferenzzeiten](https://github.com/SirGator/Nerva-Token/blob/11f3d86/docs/benchmarks/text-pilot.md#int8-exporte-des-kompakten-prosamodells)

Kombinierte INT8-Archive können ihre gerundeten Synapsen
beim Laden als FP32-Arbeitstabelle für gepackte Inferenz
bereitstellen. Bei 16 parallelen Prompts steigt der
mittlere Greedy-Durchsatz über drei Modellseeds um
23,2 % auf CPU und 24,0 % auf CUDA. Alle getesteten
Fortsetzungen stimmen mit der kompakten Referenz überein.
Die Arbeitstabelle benötigt 125.376 statt 36.568 Bytes.
Die Dateigröße des kombinierten INT8-Exports bleibt
2.107.079 Bytes.
[Ladepfad und Benchmark](https://github.com/SirGator/Nerva-Token/blob/c6353f9/docs/benchmarks/text-pilot.md#int8-archiv-mit-expandierten-arbeitsgewichten)

Das kompakte Subword-Prosamodell wurde mit drei Seeds
von 4.096 auf 8.192 Updates fortgesetzt. Bei 8.192
Updates erreicht es 1,9589 Nats pro Testzeichen, nach
1,9799 bei 4.096. Die Referenzen erreichen am Ende
1,9819 für den Transformer und 1,8981 für das Bigramm.
In freier Generierung steigen die verschiedenen
bekannten Wortformen von 660 auf 699 und wiederholte
Zeichen-Vierergruppen von 120 auf 151. Beide
Trainingsbudgets ergeben 0/216 exakte nächste Wörter.
Der niedrigere Testverlust allein zeigt hier keinen
verlässlichen Fortschritt bei freier Textgenerierung.
[Versuch, Rohdaten und Auswertung](https://github.com/SirGator/Nerva-Token/blob/c3c09ce/docs/benchmarks/text-pilot.md#kompaktes-subword-modell-nach-8192-updates)

Die Prosa-Erstwortprobe vergleicht dieselben Wortpaare
im Originalkontext und in elf anderen Prompts aus
demselben Buchausschnitt. Bei 8.192 Updates verbessert
der Originalkontext die mittlere Buchwortmarge in der
Variante mit führendem Leerzeichen um 0,0256 Nats pro
Suffix-Zeichen. In 397 von 792 Einzelvergleichen ist
diese Marge im Original höher. Bei freiem Sampling mit
erhaltener Wortgrenze treffen beide Budgets 3/216
Buchwörter. Die Stichprobe zeigt nur eine schwache
Kontextwirkung bei der Wortwahl und keinen beobachteten
Erstwortgewinn durch das längere Training.
[Kontrollierte Wortpaare und Sampling](https://github.com/SirGator/Nerva-Token/blob/449219b/docs/benchmarks/text-pilot.md#kontextkontrolle-bei-der-erstwortwahl)

Der Token-Pilot unterstützt einen gepaarten
Trainingsvergleich mit und ohne Zustandsaufbau vor
denselben 96 Zielvorhersagen je Update. Sechs Läufe
setzen drei Prosacheckpoints um je 512 Updates fort.
Bei 48 Vorhersagen je Testfenster liegen die
Testverluste bei 1,95213 Nats pro Zeichen mit
24 zusätzlichen Präfix-Tokens und bei 1,95219 ohne.
Beide Arme treffen 2/216 exakte erste Buchwörter.
Das Präfix erhöht die gemessene Trainingszeit des
Segments von 68,0 auf 134,5 Sekunden. Dieser Versuch
stützt keine allgemeine Qualitätsverbesserung durch
Vorlauf im Suffixtraining.
[Trainingspfad, Test und freie Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/166111d/docs/benchmarks/text-pilot.md#präfix-im-suffixtraining)

Baby-1 wurde in zwei Offline-Gästen bei konstantem
Startbild mit vertauschten A/B-Wirkungen geprüft.
Beide lokal lernenden Hosts verwendeten am Ende der
normalen Phase die wirksame Taste in 16/16
Gelegenheiten. In der zweiten Hälfte der getauschten
Phase erreichten sie 7/16 gegenüber 6/16 beim
eingefrorenen Vergleich. Alle sieben Wirkungen stammen
aus einem Netzstart. Der andere erfuhr im getauschten
Abschnitt keine sichtbare Wirkung. Nach Rückstellung
erreichte der lokale Arm erneut 16/16. Die
Wiederanpassung verfehlte das vorab gesetzte
Kriterium. Alle 192 Entscheidungen wurden mit den
physischen Bildpaaren und einem nativen Replay geprüft.
[VM-Versuch, Rohdaten und Replay](https://github.com/SirGator/NERVA_Modell/blob/bd6f2ae/research/action_effect/debian_goal_choice/adaptive_layout_live/README.md)

Im gepaarten Replay der getauschten Belegung genügte
eine vorgegebene Erfahrung mit der neu wirksamen Taste
und gemessenen Effektpulsen für jeweils 11/15 wirksame
eigene Folgeentscheidungen. Mit stummgeschaltetem
Effektkanal waren es 2/15 und 0/15. Eine getrennte
Motorsteuerung reagiert auf vier ausbleibende native
Wirkungsrückmeldungen mit einem einmaligen Versuch der
Gegentaste. Auf denselben zwei archivierten Netzstarts
stieg die Zahl wirksamer nativer Entscheidungen in der
zweiten Hälfte von 7/16 auf 13/16. Die beiden
Steuerungseingriffe gehen nicht als Treffer ein.
Der Schwellenwert wurde am Archiv gewählt. Die
Übertragung auf neue Live-Netzstarts ist offen.
[Interventionsvergleich, Motorsteuerung und Replay](https://github.com/SirGator/NERVA_Modell/blob/dc49535/research/action_effect/debian_goal_choice/adaptive_layout_replay/README.md)

Die begrenzte Gegentasten-Erkundung erfüllte das
vorab gesetzte Kriterium in zwei neuen Offline-Gästen.
Bei vertauschter und bei wiederhergestellter
Belegung erzielte der Reglerarm in der jeweils
zweiten Hälfte 16/16 wirksame native Vorschläge,
der ebenfalls lokal plastische Kontrollarm 8/16.
Der Regler prüfte pro Netzstart einmal die Gegentaste,
in einem Gast nach dem Tausch und im anderen nach
Rückstellung. Diese Tests zählen nicht als native
Treffer. Alle 192 physischen Entscheidungen wurden
mit den RGB-Paaren und im nativen Replay geprüft.
[Live-Versuch, Auswertung und Protokolle](https://github.com/SirGator/NERVA_Modell/blob/2b9b3f6/research/action_effect/debian_goal_choice/adaptive_layout_recovery_live/README.md)

Für die Gegentasten-Erkundung ist das Eingriffsbudget
in Lean bewiesen. Nach vier aufeinanderfolgenden
wirkungslosen Vorschlägen einer zuvor wirksamen Taste
löst der nächste gleiche Vorschlag einen Test der
Gegentaste aus. Ein erzwungener Test verbraucht die
Freigabe. Vom neutralen Start an kann die Zahl der Tests
die Zahl positiver Wirkungsrückmeldungen nicht
übersteigen. Der Lean-Replay stimmt bei allen 96
Entscheidungen der beiden Live-Reglerarme
mit den quittierten Gastaktionen überein. Der Beweis
betrifft die Motorsteuerung. Die Wiederanpassung der
nativen Auswahl bleibt ein experimenteller Befund.
[Lean-Beweise und Protokollabgleich](https://github.com/SirGator/NERVA_Math/blob/21906bd/research/investigations/Baby1BoundedRecovery.md)

Das gemeinsam nachtrainierte Mehrskalen-Gedächtnis
senkt bei 24 Vorhersagen je Fenster den Prosa-Testverlust
gegenüber dem gleich lange nachtrainierten Nullmix von
1,9678 auf 1,9618 Nats pro Zeichen. Das Abschalten der
Speicherbahn bei denselben Backbone-Gewichten erhöht
den Verlust auf 2,0030. Die ursprüngliche Referenz
vor dem Nachtraining erreicht 1,9589. Beide aktiven
Nachtrainingsarme und die ursprüngliche Referenz
erzielen je 3/216 exakte erste Buchwörter. Die
Ablation zeigt einen Beitrag der Speicherbahn zur
Vorhersage, ohne einen Gewinn bei dieser freien
Erstwortprobe zu belegen.
[Prosa-Versuch, Archivevaluation und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/6062f5e/docs/benchmarks/text-pilot.md#mehrskalen-gedächtnis-auf-dem-subword-prosamodell)

Die Prosa-Samplingprobe umfasst jetzt 256 Zeichen je
Fortsetzung und 20 Prompts. Mit aktivem
Mehrskalen-Gedächtnis wiederholen sich 4.925 von 45.540
Vierergruppen gegenüber 5.684 bei denselben Gewichten
mit abgeschaltetem Speicher. Das gleich lange
nachtrainierte Modell mit Mischanteil null erreicht
4.907. Eine einzelne Vierergruppe tritt mindestens
achtmal in 15 von 180 Speicher-Fortsetzungen auf,
gegenüber 0 von 180 in der Nullmix-Kontrolle.
Die 90 bisherigen 64-Zeichen-Referenzen bleiben
bytegleich. Die Ergebnisse unterscheiden die
Häufigkeit von Wiederholungen von ihrer Konzentration
auf einzelne Sequenzen.
[Freie Fortsetzungen mit 64 und 256 Zeichen](https://github.com/SirGator/Nerva-Token/blob/9b674ce/docs/benchmarks/text-pilot.md#freie-fortsetzungen-bis-256-zeichen)

Die Wiederholungsstrafe ist jetzt auch für deklarative
Sampling-Pfade konfigurierbar. Auf dem Validierungsbuch
wurde Faktor 1,4 für die letzten 24 Tokens gewählt.
Im Prosa-Test sinken wiederholte Vierergruppen beim
Speicherarm von 4.925 auf 4.171 und Fortsetzungen mit
starker Wiederholung von 15/180 auf 2/180. Der
Nullmix-Arm erreicht mit derselben Einstellung 4.045
statt 4.907 wiederholte Vierergruppen. Die exakten
Erstworttreffer bleiben selten, mit 4/216 beim
Speicherarm und 5/216 beim Nullmix-Arm.
[Validierungsauswahl und freies Test-Sampling](https://github.com/SirGator/Nerva-Token/blob/93654d9/docs/benchmarks/text-pilot.md#wiederholungsstrafe-für-freie-fortsetzungen)

Die Prosa-Kontextprobe vertauscht Vorgeschichten aus
denselben Testausschnitten bei identischen letzten
zwei BPE-Tokens und identischer Zielpassage. Der
Speicherarm bevorzugt den Originalprompt bei 48
Prompt- und 16 Zieltokens in 260 von 516
Messungen. Die mittlere Marge beträgt +0,000830
Nats pro Zieltoken, davon +0,000386 im Mittel
über die letzten zwölf Zieltokens. Die Arme
ohne aktive Speicherbahn liefern für 24 und 48
Prompt-Tokens exakt gleiche Verluste. Damit ist
der gemessene Vorteil des längeren Kontexts
in diesem Prosamodell sehr klein.
[Kontexttausch, Paarauswahl und Einzelverluste](https://github.com/SirGator/Nerva-Token/blob/2ba2bc8/docs/benchmarks/text-pilot.md#gleiche-wortgrenze-vertauschter-prosakontext)

Im Prosaversuch wurde die langsame Retention von
0,95 statt 0,75 gestartet. Nach 256 identischen
Trainingsupdates liegen die drei gelernten Retentionen
zwischen 0,9994 und 1. Die langsame Bahn kann damit
innerhalb von 48 Schritten aus Null höchstens 2,67 %
der Eingabeamplitude erreichen. Der mittlere
Testverlust bei 48 Vorhersagen sinkt leicht von
1,95993 auf 1,95695 Nats pro Zeichen. Die
Originalkontextmarge sinkt dagegen bei allen drei
Seeds. Für die Zieltokens 5 bis 16 fällt sie von
0,000386 auf rund 0,000003 Nats pro Token.
[Gelernte Retentionen, Kontexttausch und freie Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/622d68c/docs/benchmarks/text-pilot.md#langsamere-retention-als-startwert)

Eine Projektion auf höchstens 0,97 hält die langsame
Gedächtnisskala nach Start bei 0,95 aufnahmefähig.
Gegenüber dem unbeschränkten Lauf verbessert sich
die Kontextmarge in allen drei Seeds. Für die
Zieltokens 5 bis 16 steigt sie von rund 0,000003
auf 0,000210 Nats pro Token. Die ältere
Startretention 0,75 erreicht hier 0,000386.
Der mittlere Testverlust bei 48 Vorhersagen
steigt gegenüber dem unbeschränkten Lauf von
1,95695 auf 1,95865 Nats pro Zeichen. Bei den
freien Erstwortproben bleiben die Trefferzahlen
in beiden Decodereinstellungen gleich.
[Projektionsgrenze, Kontextprobe und Testdaten](https://github.com/SirGator/Nerva-Token/blob/c777ca3/docs/benchmarks/text-pilot.md#obergrenze-für-die-langsame-retention)

Der Prosa-Pilot unterstützt gemeinsames Nachtraining
mit dem vorhandenen kausalen Attention-Readout.
Nach 256 gepaarten Updates erreicht er bei 48
Vorhersagen 1,95752 Nats pro Testzeichen, gegenüber
1,96579 bei Mischanteil null. Die Marge für
den Originalkontext steigt auf 0,001803 Nats
pro Zieltoken. Für die Zieltokens 5 bis 16
erreicht sie 0,001524 gegenüber 0,000386 im
Mehrskalen-Speicherarm. Bei Abschaltung des
Attention-Readouts derselben Gewichte fällt
die späte Marge gegen null. Die freien
Erstwortproben bleiben bei 4/216 mit und ohne
Wiederholungsstrafe.
[Attention-Nachtraining und kontrollierte Prosa-Auswertung](https://github.com/SirGator/Nerva-Token/blob/4b47d43/docs/benchmarks/text-pilot.md#kausale-attention-auf-dem-subword-prosamodell)

Der Prosa-Pilot unterstützt gemeinsames Nachtraining
mit dem projizierten Delta-Gedächtnis. Seine
21 × 327 Speichermatrix bleibt über die Sequenz
konstant groß. Bei 48 Vorhersagen sinkt der
Testverlust gegenüber dem gepaarten Nullmix
von 1,96579 auf 1,95964 Nats pro Zeichen.
Mit abgeschaltetem Speicher desselben Archivs
steigt er auf 1,99288. Die Kontextmarge für die
Zieltokens 5 bis 16 liegt bei −0,000119 Nats
pro Token gegenüber +0,001524 mit kausaler
Attention. Die freie Erstwortprobe erreicht
3/216 ohne und 6/216 mit Wiederholungsstrafe.
[Projiziertes Delta-Gedächtnis auf Prosa](https://github.com/SirGator/Nerva-Token/blob/9bed3f4/docs/benchmarks/text-pilot.md#projiziertes-assoziatives-gedächtnis-auf-subword-prosa)

Für das projizierte Delta-Gedächtnis ist der
historische Anteil des gemischten Readouts in Lean
beschränkt. Bei gleichen Folgeschreibvorgängen,
gleicher normalisierter Abfrage und gleichen
direkten Merkmalen sinkt die obere Schranke für
die Ausgabedifferenz mit dem Faktor `m · rⁿ`.
Die im Prosaversuch gelernten Retentionen ergeben
einen nominalen Faktor unter 0,0363 nach 16 und
unter 0,00212 nach 48 gemeinsamen Schreibschritten.
Der Beweis gilt für die reellwertige Matrix.
Die Übereinstimmung der Folgeeingaben muss bei
einem konkreten Kontexttausch getrennt geprüft werden.
[Lean-Beweise und Einsetzen der Versuchswerte](https://github.com/SirGator/NERVA_Math/blob/294406d/Token/Research/ProjectedDeltaHistory.md)

Der Sensory-Versuch trennt Bildkontextwechsel von
A/B-Belegungswechseln über sechs Abschnitte in zwei
neuen Offline-Gästen. Der Reglerarm verfehlt das
vorab gesetzte Kriterium bei den Belegungswechseln.
In der jeweils zweiten Hälfte sind beide Arme mit
8/12 und 9/12 gleichauf. Bei der Rückkehr zum ersten
sichtbaren Kontext erreicht der Reglerarm 12/12
gegenüber 6/12. Ein einmaliger Gegentastentest in
einem Gast trennt dort die folgenden Lernverläufe.
Der zweite Gast zeigt keine Reglerintervention.
Alle 288 Entscheidungen sind anhand physischer
Bildpaare und im nativen Replay überprüft.
[Versuchsplan, Phasen und Rohprotokoll](https://github.com/SirGator/NERVA_Modell/blob/9a30f1f/research/action_effect/debian_goal_choice/adaptive_layout_recovery_contexts/README.md)

Der Sensory-Replay vergleicht den globalen Regler
mit getrennten Reglerzuständen für zwei tonische
Eingabefolgen. Bei vier Einzelkontext-Verläufen
stimmen die Entscheidungen exakt überein. In
den beiden Mehrkontext-Verläufen erreichen der
globale Regler 61/72, der indexierte Regler
55/72 und die Kontrolle 49/72 wirksame native
Vorschläge in den zweiten Phasenhälften. Die
Indizierung verschiebt den einzigen Eingriff
von Phase 3 auf Phase 5. Der frühere Eingriff
des globalen Reglers ergibt sich aus der im
anderen Kontext zuletzt wirksamen Taste.
[Vergleich, Einzelentscheidungen und Replay](https://github.com/SirGator/NERVA_Modell/blob/04563d8/research/action_effect/debian_goal_choice/adaptive_layout_indexed_replay/README.md)

Die reguläre Token-CLI lädt mit `--archived-readout`
das gespeicherte Readout eines Prosa-Exports. Sie
unterstützt Greedy-Ausgabe und reproduzierbares
Sampling mit Temperatur und Wiederholungsstrafe.
An je einem Attention-, Delta- und Mehrskalenarchiv
stimmen die ersten 64 generierten Zeichen mit
der jeweiligen Benchmark-Ausgabe exakt überein.
[Aufruf und Archivoptionen](https://github.com/SirGator/Nerva-Token/blob/9efa26a/README.md)

Die Token-CLI verarbeitet mit `generate-stream` mehrere Prompts
nacheinander durch ein einmal geladenes Archiv. Jeder Prompt startet
mit eigenem Modellzustand und demselben konfigurierten Sampling-Seed.
Bei 20 zurückgehaltenen Prompts und jeweils 32 Ausgabetokens stimmen
die Ausgaben exakt mit den entsprechenden Einzelaufrufen überein.
Die mediane Gesamtlaufzeit aus drei CPU-Messungen sinkt bei Attention
von 1.075,6 auf 421,1 ms, beim assoziativen Readout von 1.092,4 auf
429,0 ms und beim mehrskaligen Readout von 1.073,3 auf 404,2 ms.
Die Messung umfasst Prozessstart, Archivladen und Generierung.
[Aufruf und Messbedingungen](https://github.com/SirGator/Nerva-Token/blob/b5ef50b/README.md)

Die Prosa-Auswertung variiert den Reset-Abstand
über 24, 48, 96 und 192 Vorhersagen bei identischen
Zielpositionen und drei Seeds. Bei 192 Vorhersagen
liegt der mittlere Testverlust mit kausaler
Attention bei 1,95319 Nats pro Zeichen, mit
projiziertem Delta-Gedächtnis bei 1,95879.
Attention profitiert in allen Seeds stärker vom
größeren Reset-Abstand. Das Delta-Gedächtnis
liegt bei Seed 17 auf beiden Testbüchern weiterhin
vorn. Das gespeicherte Attention-Fenster umfasst
weiterhin höchstens 24 Readout-Zustände.
[Auswertung und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/de2574a/docs/benchmarks/text-pilot.md#seltenerer-zustandsreset-bei-der-prosa-auswertung)

Die reguläre Token-CLI vergleicht freie Fortsetzungen
an 24 Testbuchpositionen mit 48 und 192 Promptzeichen.
Die längere Variante erweitert jeweils denselben Suffix.
Über drei Modell- und drei Sampling-Seeds ändert sich
kein exakter Erstworttreffer. Bei kausaler Attention
ändern sich die ersten 64 generierten Zeichen in 22/216
Paaren und beim Delta-Gedächtnis in 25/216 Paaren.
Die Nullmix-Kontrolle und das Mehrskalen-Gedächtnis
liefern jeweils 216/216 identische Präfixe. Zwei
Auswertungen liefern bytegleiche Rohdaten. Die
Erstwortprobe misst die Übereinstimmung mit der
Buchfortsetzung.
[Versuchsplan und Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/d4afcee/docs/benchmarks/text-pilot.md#freie-fortsetzungen-mit-längerem-buchprompt)

Die Readout-Fits unterstützen Präfixablation für
Attention, projiziertes Delta- und Mehrskalen-Gedächtnis.
Warme und kalte Arme bewerten dieselben Zieltokens.
Im Prosalauf mit drei Seeds, je 256 Zusatzupdates und
24 Präfixübergängen steigt die Trainingszeit bei Attention
und Delta-Gedächtnis um rund 77 bis 80 Prozent. Der mittlere
Testverlust steigt bei 24, 48 und 192 Vorhersagen zwischen
Resets für beide Readouts. Bei 192 Vorhersagen erreicht
Attention 1,94177 Nats pro Zeichen im kalten und 1,94584 im
warmen Arm. Beim Delta-Gedächtnis sind es 1,95208 und
1,95306. Seed 91 profitiert beim Delta-Gedächtnis vom
Präfix. Freie Fortsetzungen enthalten mit warmem Präfix
bei Attention weniger wiederholte Vierergruppen und
beim Delta-Gedächtnis mehr.
[Versuchsplan, Verluste und freie Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/e1a4721/docs/benchmarks/text-pilot.md#präfixtraining-mit-attention-und-delta-gedächtnis)

Die Sensory-Wiedergabe prüft einen Gegentastentest
nach vier erfolglosen Ausführungen derselben Taste.
Er benötigt keine zuvor wirksame Taste. Auf allen
sechs archivierten Netzstarts stimmen Vorschläge,
Aktionen und Rückmeldungen exakt mit dem globalen
Regler überein. In den gekreuzten Protokollen erzielen
beide 61/72 wirksame eigene Vorschläge in den
zweiten Phasenhälften, gegenüber 49/72 ohne Regler
und dem Erwartungswert von 36/72 bei fairer A/B-Wahl.
Die archivierten Tastenwirkungen bestätigen pro Phase
genau eine wirksame Taste. Ein Kaltstart mit anhaltend
falschem Vorschlag vor der ersten wirksamen Rückmeldung
bleibt als eigener VM-Versuch offen.
[Versuchsplan, Replays und Zufallsreferenz](https://github.com/SirGator/NERVA_Modell/blob/5cee371/research/action_effect/debian_goal_choice/adaptive_layout_miss_replay/README.md)

Die physische Sensory-Kaltstartprüfung nutzt zwei
frische Offline-Gäste mit gegensätzlicher A/B-Belegung.
Eine native Vorprüfung von 128 Netzstart-Belegungs-Paaren
lieferte höchstens vier aufeinanderfolgende gleiche
Fehlausführungen vor dem ersten Effekt. In den zwei
gezielt gewählten Gästen wechseln Kontrolle, globaler
Regler und Vier-Fehlversuche-Regler bei Gelegenheit fünf
zur wirksamen Taste. Mit Schwelle drei erzeugt ein
Gegentastentest bereits bei Gelegenheit vier den ersten
sichtbaren Effekt. Die Gesamtzahl sichtbarer Effekte
bleibt für alle Arme bei 16/24. Je Arm sind 12/12 eigene
Vorschläge in der zweiten Hälfte wirksam. Alle 96
Entscheidungen sind über die physischen RGB-Paare und
das native Replay überprüft.
[Vorprüfung, Gastprotokolle und Auswertung](https://github.com/SirGator/NERVA_Modell/blob/9ce1288/research/action_effect/debian_goal_choice/adaptive_layout_cold_live/README.md)

Der Prosalauf setzt die drei Token-Checkpoints von
8.192 auf 10.240 Updates fort. Der mittlere Testverlust
sinkt bei NERVA von 1,95891 auf 1,95651 Nats pro
Zeichen und beim kleinen Transformer von 1,98194
auf 1,97272. NERVAs terminaler Validierungsverlust
steigt bei allen Seeds. Die freien Fortsetzungen
erreichen in beiden Budgets 0/216 exakte Erstworttreffer.
Die auf dem Validierungsbuch gewählte Mischung aus
NERVA und Bigramm erreicht bei 10.240 Updates einen
Testverlust von 1,86193 gegenüber 1,89809 für das
Bigramm. Der gemessene Vorteil betrifft den
Vorhersageverlust. Reine NERVA-Trainingsläufe können
zusätzliche Testbücher jetzt direkt bewerten.
[Checkpoints, Verluste und Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/ceb251c/docs/benchmarks/text-pilot.md#fortsetzung-auf-10240-updates)

Der Token-Prosapilot exportiert auf Wunsch jeden neuen
Beststand der vollständigen Validierung als
fortsetzbares Trainingsarchiv und festes Inferenzarchiv.
Bei der Fortsetzung von 8.192 auf 10.240 Updates wählt
das Validierungsbuch bei allen drei Seeds Update 9.728.
Der mittlere Verlust beträgt 2,02421 Nats pro Zeichen
bei der Validierung und 1,95758 auf den Testbüchern.
Der Abschlussstand erreicht 2,04884 und 1,95651.
Die ausgewählten Zwischenstände zeigen in der
Stichprobe freier Fortsetzungen keinen Vorteil bei
exakten Erstworttreffern oder wiederholten Vierergruppen.
Die zusätzlichen Validierungen ändern die
Abschlussarchive byteweise nicht.
[Checkpoints, Verlauf und Generierungsprobe](https://github.com/SirGator/Nerva-Token/blob/7ac3efd/docs/benchmarks/text-pilot.md#export-nach-vollständigem-validierungsverlust)

Die Prosa-Auswertung prüft freie Fortsetzungen der
auf dem Validierungsbuch gewählten Mischung aus NERVA
und Bigramm. Die 24 Testprompts behalten ihre Wortgrenze.
Mit drei Modell- und drei Sampling-Seeds erreicht jede
Verteilung bei 10.240 Updates 0/216 exakte Erstworttreffer.
Die Mischung erzeugt 253/13.176 wiederholte
Zeichen-Vierergruppen, gegenüber 228/13.176 bei NERVA
und 198/13.176 beim Bigramm. Der zuvor gemessene Vorteil
der Mischung beim Verlust auf vorgegebenen Testtokens
überträgt sich in dieser Stichprobe weder auf die
Erstworttreffer noch auf die Wiederholungsrate.
[Versuchsplan und freie Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/2fcf848/docs/benchmarks/text-pilot.md#freie-generierung-mit-der-kalibrierten-mischung)

Die Prosa-Probe wendet eine Wiederholungsstrafe
auf die fertige Tokenverteilung an. Die Masse
vor kurzem verwendeter Tokens wird einmal
durch 1,4 geteilt und neu normiert. Bei 10.240
Updates sinkt die Zahl wiederholter Zeichen-
Vierergruppen in der Mischung von 253 auf 200
je 13.176. NERVA erreicht mit demselben Faktor
243/13.176, das Bigramm 261/13.176. Der Anteil
bekannter vollständiger Wörter sinkt in der
Mischung von 1.602/2.579 auf 1.505/2.508.
Alle Arme bleiben bei 0/216 Erstworttreffern.
Die unbestrafte Probe ist bytegleich reproduziert.
[Versuch und Einzelmessungen](https://github.com/SirGator/Nerva-Token/blob/f9f4cf3/docs/benchmarks/text-pilot.md#wiederholungsstrafe-auf-der-gemischten-verteilung)

Der Token-Skalierungspfad trainiert erstmals ein
Small-Modell mit 994.464 Koeffizienten, 4.096
BPE-Tokens und 256 Tokens Kontext auf CUDA. Das
erweiterte Korpus umfasst 1.181.065 Trainingstokens.
Der Seed-17-Pilot erreicht 128 Updates und
reproduzierbare Inferenz aus dem Export. Die
Transformer-Referenz hat 994.384 Parameter. Beim
gemeinsamen Budget liegt NERVA auf beiden
Testbüchern knapp vor dem Transformer und hinter
dem Bigramm. Freie Texte enthalten weiterhin
Wortfragmente und unzusammenhängende Passagen.
Der Vergleich von Update 8 bis 16 reproduziert
die protokollierten CPU- und CUDA-Trainingsverluste.
Bei zwei Fenstern pro Update erreicht CUDA rund
561 Vorhersagen/s gegenüber 1.118 auf der CPU.
In einer separaten Probe führt trunkiertes BPTT die Aktivität über
zwei 256er-Abschnitte einer 512er-Sequenz fort.
[Small-Pilot, Korpus und Archive](https://github.com/SirGator/Nerva-Token/blob/1930cad/docs/benchmarks/scale-training.md)

Der Small-Trainingsvergleich aus Update 8 bestätigt
den Ausgabekopf als konkreten Durchsatzhebel. Mit
zusammenhängenden Gewichtslesezugriffen steigen die
Vorhersagen/s auf CUDA von 572 auf 1.390 und auf
der CPU von 1.123 auf 2.716. Die Exporte bleiben
innerhalb jedes Backends bytegleich. Ein gemeinsamer
Upload für CUDA-Zelleingaben und Koeffizienten
liefert allein keinen messbaren Durchsatzgewinn.

Mit dem eingefrorenen BPE-Tokenizer und derselben
Backbone-Konstruktion wurden Medium (5.001.712)
und Large (20.002.992 Koeffizienten) auf CUDA
trainiert und exportiert. Bei Medium geht der
vollständige Validierungsverlust nach vier Updates
von 12,79405 bei Head-Lernrate 0,02 auf 9,57341
bei 0,002 zurück. Der Lauf mit 0,002 erreicht bei
Update 16 einen Verlust von 9,04354. Die passende
Transformer-Referenz liegt auf beiden Testbüchern
vorn. Large ist nach einem 256-Token-Update
technisch verifiziert. Seine hohe Initialverlustzahl
macht die Readout-Skalierung zu einem konkreten
Startpunkt für den nächsten Skalierungsversuch.
[GPU-Leistung, Medium-Vergleich und Large-Archive](https://github.com/SirGator/Nerva-Token/blob/d453cee/docs/benchmarks/scale-training.md)

Eine breitenabhängige Initialisierung des Token-Ausgabekopfs
skaliert die Startgewichte mit der Quadratwurzel aus
Referenzbreite durch Readout-Breite. Bei Seed 17 sinkt
der Startverlust bei Medium von 10,01053 auf 8,64681
und bei Large von 14,57448 auf 8,63121 Nats pro Token.
Medium verbessert bei konstanten Daten und Lernraten
nach 16 Updates beide Testverluste. Large durchläuft
vier CUDA-Updates mit Archiv- und Inferenzprüfung.
Der kurze Lauf dient der Überprüfung des Starts.

Small verwendet die bisherige Initialisierung und
setzt den Stand von Update 128 auf 512 fort. Die
Testverluste betragen danach 6,28247 und 6,33917
Nats pro Token, unter Bigramm und dem parametergleichen
Transformer in diesem Seed. Auf 24 zurückgehaltenen
Prompts und drei Sampling-Seeds bleiben die exakten
Erstworttreffer bei 0/72. Die Zahl der wiederholten
Zeichen-Vierergruppen steigt von 62 auf 81 je 4.392.
[Startverluste, Testbücher und Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/352bdfc/docs/benchmarks/scale-training.md)

Baby-1 läuft auf einer Offline-VM-Arbeitsfläche mit
zwölf Funktionen. Zwei Netzstarts wurden im plastischen,
eingefrorenen und zufälligen Arm über sechs Blöcke mit
wechselnden Ausgangspositionen verglichen. Alle 432
physischen Entscheidungen wurden nativ reproduziert.
Ein plastischer Lauf setzte den gemeinsamen VM- und
Modellcheckpoint nach Schritt 36 in neuen Prozessen fort.
Bei 144 Gelegenheiten je Arm gab es 14, 10 und 21
sichtbare Funktionsaufrufe. Der plastische Arm nutzte
erst in den späteren Blöcken Funktionen und zeigte
keine Wiederverwendung einer frühen Funktion. Die
Startprobe umfasst 1,728 Sekunden Modellzeit je Gast.
Ein Leistungsvorteil gegenüber der Zufallsreferenz
und die geplanten Langzeitphasen bleiben offen.
[Mehrfunktionsumgebung, Sitzungen und Replay](https://github.com/SirGator/NERVA_Modell/blob/026d799/research/baby1_workbench/README.md)

Im gepaarten Baby-1-Folgeversuch löste eine gespeicherte
Zufallswahl 28 Gleichstände zwischen den frühesten
Motorquoren auf. Die Warteentscheidungen sanken von
58 auf 6 je 144 Schritte. Die sichtbaren Funktionsaufrufe
stiegen von 14 auf 21 und erreichten damit den Wert
der Zufallsreferenz. Gezielte Wiederverwendung blieb
in beiden Netzstarts aus. Der Lauf mit Seed 90601
setzte die VM und das native Modell nach Schritt 36
aus dem gemeinsamen Checkpoint fort.
[Motorprotokoll und Folgeversuch](https://github.com/SirGator/NERVA_Modell/blob/da1de60/research/baby1_workbench/TIE_BREAK.md)

Im Baby-1-Langzeitvergleich sind die ersten fünf
Minuten Modellzeit für alle drei Arme geprüft.
Der plastische Arm erzielte 18 sichtbare
Funktionsaufrufe, eingefrorene Gewichte fünf und
die Zufallsreferenz 1.473. Im getrennten
Randversuch stiegen die Aufrufe durch eine
Hostregel von 12 auf 34. Anschließend wechselte
der Zeiger über 2.053 Schritte zwischen zwei
Positionen. Beide Befunde begrenzen die Aussage
über selbstständiges Navigieren. Die Auswertung
nach zehn Minuten und einer Stunde läuft weiter.
[Langzeitprotokoll und Randprobe](https://github.com/SirGator/NERVA_Modell/blob/0932d62/research/baby1_workbench/LONG_RUN.md)

Bei Token Large verringerte eine Head-Lernrate von
0,0002 den Validierungsverlust nach 32 Updates
von 9,881 auf 8,345 Nats pro Token gegenüber
0,002 bei gleichem Seed und Updatebudget. Auf 72
generierten Fortsetzungen sank die Wiederholung
von Zeichen-Vierergruppen. Die Zahl exakter
Erstworttreffer sank von zwei auf null. Die
Generierungsprobe vergleicht Checkpoints nach
vier und 32 Updates und isoliert den
Lernrateneffekt daher nur im Validierungsvergleich.
[Large-Training und Generierung](https://github.com/SirGator/Nerva-Token/blob/95afade/docs/benchmarks/scale-training.md)

Der größere Token-Korpus umfasst 26 Trainingsbücher
mit 22,4 Millionen normalisierten Zeichen. Die
bestehenden Validierungs- und Testdateien behalten
ihre Prüfsummen. Eine Prüfung über die vollständigen
Bücher fand bei 80 Paaren aus verschiedenen Splits
keine identische normalisierte 16-Wort-Folge.
Ein Small-Lauf mit 4.096 BPE-Tokens und
parametergleicher Transformer-Referenz startet
auf diesem Korpus.
[Quellen, Prüfsummen und Split-Prüfung](https://github.com/SirGator/Nerva-Token/blob/d75bb7a/docs/benchmarks/scale-training.md)

Am ersten gemeinsamen Zehn-Minuten-Checkpoint
erzielte Baby-1 19 sichtbare Aufrufe mit lokalem
Lernen, 36 mit eingefrorenen Gewichten und
2.933 bei Zufallswahl. Beide plastischen
Starts zeigten schon in den ersten zwei
Modellminuten eine Randblockade. In der
separaten Pendelprobe verkürzte eine Hostregel
die längste Folge von 2.053 auf vier Schritte.
Die sichtbaren Aufrufe sanken von 34 auf zwölf.
Die langen plastischen Läufe stoppten nach
jeweils rund zehn realen Minuten ohne wirksame
Eingabe an der Prüfung der Gastoberfläche.
Ein separater Test untersucht die X11-
Bildschirmabschaltung.
[Baby-1-Messungen und VM-Diagnose](https://github.com/SirGator/NERVA_Modell/blob/80606ee/research/baby1_workbench/LONG_RUN.md)

Nach 512 Updates liegt Medium bei 6,654 und
6,638 Nats pro Token auf den Testbüchern.
Es erreicht in Seed 17 auf dem kleineren Korpus
geringere Verluste als Transformer und Bigramm.
Large liegt bei 128 Updates hinter der
kalibrierten Transformer-Referenz. Small erzielt
bei Update 3.072 auf dem erweiterten Korpus
5,646 und 5,737 Nats pro Token, bei null
exakten Erstworttreffern in 72 Versuchen.
Ein gepaarter Small-Vergleich mit zusätzlich
verarbeiteten Präfixfenstern änderte den Verlust
in beiden Testbüchern um weniger als 0,001
Nats pro Token. Die längeren Läufe und die
Wiederholungen bleiben zur Bewertung offen.
[Skalierung, Testverluste und Zustandsübernahme](https://github.com/SirGator/Nerva-Token/blob/a07c155/docs/benchmarks/scale-training.md)

Die Transformer-Referenz kann ihre Gewichte und ihren
AdamW-Zustand jetzt gemeinsam mit dem NERVA-Trainingslauf
fortsetzen. Beide fortgesetzten Läufe erzeugten in einem
CLI-Test byteidentische Checkpoints zum durchgehenden Lauf.
[Fortsetzen von Transformer-Vergleichen](https://github.com/SirGator/Nerva-Token/blob/85ce4ce/docs/benchmarks/scale-training.md)

Bei Baby-1 senkte lokale Motorrückmeldung nach zwei Minuten
Modellzeit die blockierten Bewegungen von 4.951 auf 548.
Die sichtbaren Aufrufe stiegen von eins auf 894 und betrafen
durchgehend Schreiben. Im getrennten Dreiarmvergleich nach
fünf Minuten lag der plastische Arm bei drei sichtbaren
Funktionen und die Zufallsreferenz bei zwölf. Die Messpunkte
liegen vor dem Test zielgerichteter Wiederverwendung.
[Geprüfte Baby-1-Messpunkte](https://github.com/SirGator/NERVA_Modell/blob/bcff138/research/baby1_workbench/LONG_RUN.md)

Der Bericht für die Greedy-Generierung prüft pro Lauf die
24 festgelegten Prompts aus den beiden Testbüchern und
exportiert beide vollständigen Fortsetzungen je Prompt.
Wiederholungen und Wortstatistik werden für dieselbe
Zeichenlänge ausgewertet. Das Prüfwerkzeug wurde mit der
Ausgabe eines einzelnen realen Promptvergleichs validiert.
[Auswertung der Greedy-Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/7a0e6c5/docs/benchmarks/scale-training.md)

Für Verständlichkeit und Zusammenhang gibt es eine feste
Bewertungsskala und einen verblindeten Bogen mit gemischter
Fallreihenfolge und ausgeglichener Seitenzuordnung.
Die Auswertung prüft die Vollständigkeit und ordnet die
Bewertungen den Modellen erst am Ende zu. Die Bewertung
des laufenden Small-Vergleichs steht aus.
[Bewertungsprotokoll](https://github.com/SirGator/Nerva-Token/blob/84e1698/docs/benchmarks/scale-training.md)

Baby-1 kann im Offline-Gast einen vorgegebenen Zieltext
als sichtbare Aufgabe erhalten. Der Bericht unterscheidet
eine direkte Sendung des Zieltexts von einer Sendung nach
der Wiederherstellung aus einer gespeicherten Notiz. Ein
gepaarter Vergleich von plastischem, eingefrorenem und
zufälligem Arm unter dieser Aufgabe steht aus.
[Zieltext-Aufgabe und Erfolgskriterien](https://github.com/SirGator/NERVA_Modell/blob/dc2b0cb/research/baby1_workbench/LONG_RUN.md)

Die Transformer-Referenz berechnet bei Greedy-Generierung
pro Token nur die letzte kausale Abfrage. In einer
Small-CPU-Probe mit 192 Prompt- und 64 erzeugten Tokens
sank die Generierungszeit im Median von 4,134 auf 0,173
Sekunden. Die Fortsetzungen waren tokenidentisch.
[CPU-Messung der Transformer-Referenz](https://github.com/SirGator/Nerva-Token/blob/ae475c5/docs/benchmarks/scale-training.md)

Der vollständige Vergleich von NERVA Small und Transformer
auf 24 Testprompts ist veröffentlicht. Beide trafen ein
vorgegebenes Erstwort. NERVA wiederholte 121 von 1.464
Zeichen-Vierergruppen, die Referenz 335. Bei Seed 17
erzielte NERVA zudem auf beiden Testbüchern den
niedrigeren Verlust. Die erste modellgestützte
Textbewertung ist dokumentiert.
[Small-Fortsetzungen und Messwerte](https://github.com/SirGator/Nerva-Token/blob/4599d37/docs/benchmarks/scale-training.md)

Die dichten CPU-Projektionen der Transformer-Referenz
verwenden jetzt Kanalblöcke. Drei synthetische Large-Updates
mit je 256 Zielübergängen lagen im Median bei 3,301 statt
4,771 Sekunden. Verlust, Parameter und AdamW-Momente
stimmten in allen gepaarten Updates exakt überein.
[Messung der CPU-Projektionen](https://github.com/SirGator/Nerva-Token/blob/7567581/docs/benchmarks/scale-training.md)

Baby-1s Motorrückmeldung erhöhte nach fünf Minuten die
Zahl sichtbarer Aufrufe auf 1.518, alle für Schreiben.
Ohne Rückmeldung gab es acht Aufrufe über drei Funktionen.
Eine separate VM-Probe lokalisierte einen Engpass für
die Zieltext-Aufgabe. Die Anzeigen `ab` und `ba`
änderten an der getesteten Position keine aktive
Rezeptoradresse und verschoben nur einen Impulszeitpunkt.
[Baby-1-Messungen zu Funktionsvielfalt und Bildsensor](https://github.com/SirGator/NERVA_Modell/blob/8e7966d/research/baby1_workbench/LONG_RUN.md)

Die optionale Zieltextdarstellung mit zwei farbigen Feldern
macht die Reihenfolge im Bildsensor deutlicher. Bei `ab`
und `ba` stieg die Differenz von null auf sechs aktive
Rezeptoradressen. Der VM-Neustart nach zwölf Schritten
wurde geprüft. Der gepaarte Explorationslauf über zehn
Minuten Modellzeit ist gestartet.
[Baby-1-Sensorvergleich und VM-Probe](https://github.com/SirGator/NERVA_Modell/blob/f40fa97/research/baby1_workbench/LONG_RUN.md)

Die modellgestützte Bewertung der 24 gepaarten
Small-Fortsetzungen ergab für NERVA und Transformer
0,375 und 0,333 Punkte bei Verständlichkeit, sowie
0,292 und 0,125 bei Zusammenhang auf einer Skala bis
2. Kein Text erreichte den Höchstwert. Ein
unabhängiger menschlicher Vergleich steht aus.
[Small-Textbewertung und Bogen](https://github.com/SirGator/Nerva-Token/blob/2fcb368/docs/benchmarks/scale-training.md)

Der Trainer kann einen vorhandenen NERVA-Export und einen
Transformer-Checkpoint am gespeicherten Schritt für neue
Prompts auswerten. Im CLI-Test stimmten Verluste und
Fortsetzungen mit dem ursprünglichen Lauf überein. Das
erneut ausgegebene Referenzarchiv war byteidentisch. Der
Medium-Vergleich auf den 24 Testprompts ist gestartet und
speichert die trainierte Referenz zur späteren Auswertung.
[Auswertung aus Checkpoints](https://github.com/SirGator/Nerva-Token/blob/e026956/docs/benchmarks/scale-training.md)

Die feste Grenzauswertung vergleicht dieselben Testziele
mit Vorgeschichten von null bis 2.048 Tokens. Bei Small
nach 4.096 und 7.168 Updates erreichte der Backbone-Readout
auf beiden Testbüchern ab 16 Historientokens dieselben
Verluste bis zur ausgegebenen Genauigkeit. Längere
Zustandsführung allein lieferte in dieser Probe keinen
zusätzlichen Qualitätsgewinn.
[Small-Kontextmessung](https://github.com/SirGator/Nerva-Token/blob/2262905/docs/benchmarks/scale-training.md)

Baby-1 erreichte für Seed 90602 unter der stabilisierten
Gastkonfiguration den gepaarten Zehn-Minuten-Checkpoint.
Der plastische Arm nutzte drei Funktionen, der Zufallsarm
zwölf. In der anschließenden Modellminute wählte der
plastische Arm ausschließlich Auf- und Abwärtsbewegungen.
Der Zufallsarm nutzte zehn zuvor beobachtete Funktionen
erneut und vollendete eine Notizfolge. Die Einstundenläufe
sind weiterhin in Arbeit.
[Geprüfte Baby-1-Messpunkte für Exploration und Wiederverwendung](https://github.com/SirGator/NERVA_Modell/blob/73277ea/research/baby1_workbench/LONG_RUN.md)

Als mathematische Folge der gemessenen kurzen wirksamen
Historie ist jetzt eine bedingte Schranke für einen
gemeinsamen Token-Suffix formalisiert. Kontrahiert jeder
eingabeabhängige Übergang im Zustand mit einem einheitlichen
Faktor kleiner eins, nimmt die maximal mögliche Differenz
zwischen zwei früheren Zuständen geometrisch ab. Für einen
Lipschitz-Readout kommt dessen Verstärkungsfaktor hinzu.
Die Voraussetzungen wurden für die trainierten
Small-Checkpoints noch nicht nachgewiesen.
[Lean-Beweise für gemeinsame Eingabefolgen](https://github.com/SirGator/NERVA_Math/blob/304003b/Token/Stability/Contraction.lean)

Medium wird auf dem erweiterten Korpus mit Seeds 37 und 91
repliziert. Jeder Lauf vergleicht NERVA mit einer kalibrierten
Transformer-Referenz über 262.144 Trainingsübergänge und
dieselben 24 Testprompts. Seed 37 ist gestartet, Seed 91
folgt im selben Ablauf. Beide Referenzarchive werden
gespeichert.
[Medium-Replikationsprotokoll](https://github.com/SirGator/Nerva-Token/blob/2c81a71/docs/benchmarks/scale-training.md)

Der Large-Vergleich auf dem Neun-Bücher-Korpus ist bei
262.144 Trainingsübergängen abgeschlossen. NERVA
erreichte 6,8787 und 6,8570 Nats pro Token, die
parametergleiche Transformer-Referenz 6,4794 und
6,4914. Der NERVA-Endexport und das Trainingsarchiv
stimmen mit dem Validierungscheckpoint aus Update
1.024 überein. Die Untersuchung auf dem erweiterten
Korpus läuft getrennt.
[Large-Testergebnisse und Archivprüfsummen](https://github.com/SirGator/Nerva-Token/blob/ad6613f/docs/benchmarks/scale-training.md)

Der Medium-Textvergleich bei Seed 17 ist abgeschlossen.
NERVA traf eines von 24 erwarteten Erstwörtern und
wiederholte 39 von 1.464 Zeichen-Vierergruppen. Die
kalibrierte Transformer-Referenz traf kein Erstwort
und wiederholte 979 Zeichen-Vierergruppen. Beide
Modelle zeigten sprachliche Brüche. Die trainierte
Referenz ist zur erneuten Auswertung archiviert.
[Medium-Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/4fcb9f8/docs/benchmarks/scale-training.md)

Gespeicherte Token-Modelle lassen sich auch bei der
separaten Zeichen- und Tokenverlustmessung per CUDA
auswerten. Auf einem Large-Testausschnitt bewerteten
CPU und CUDA dieselben 260 Zielübergänge und erzielten
bis auf weniger als 0,00000001 Nats pro Token denselben
Verlust.
[CUDA-Auswertung des Large-Exports](https://github.com/SirGator/Nerva-Token/blob/4b0d2ac/docs/benchmarks/scale-training.md)

Large erzeugte auf denselben 72 Prompt-Seed-Kombinationen
nach Update 1.024 ein exaktes Erstwort und 525 bekannte
vollständige Wörter. Bei Update 128 waren es null und
445. Wortentstellungen und Satzbrüche bleiben sichtbar.
Der vollständige Large-Export ergab auf CPU und CUDA
dieselben Zielmengen und höchstens 0,000000119 Nats pro
Token Verlustabweichung.
[Large-Textstichprobe und Backend-Prüfung](https://github.com/SirGator/Nerva-Token/blob/fc7e2dd/docs/benchmarks/scale-training.md)

Bei der Baby-1-Zieltextaufgabe nutzte der plastische Arm
mit farbigen Feldern nach drei Modellminuten Zeichnen
und Folge, der Textarm Schreiben. Beide hatten null
Zielsendungen. Die Kontrollarme für diese Aufgaben sind
noch ausstehend.
[Baby-1-Zieltextmessung](https://github.com/SirGator/NERVA_Modell/blob/cec7697/research/baby1_workbench/LONG_RUN.md)

Der Transformer-Vergleich kann nummerierte
Trainingszwischenstände in einem konfigurierbaren
Intervall veröffentlichen. Ein CLI-Test setzte bei
Update 2 fort und erzeugte nach Update 4 dasselbe
Archiv wie der durchgehende Lauf.
[Zwischencheckpoints der Referenz](https://github.com/SirGator/Nerva-Token/blob/ad7b8b1/docs/benchmarks/scale-training.md)

Die modellgestützte Beurteilung der Medium-Fortsetzungen
bei Seed 17 ergab für NERVA und Transformer im Mittel
0,958 und 0,042 Punkte für Verständlichkeit sowie
0,292 und 0,000 für Zusammenhang. Beide blieben
unter der höchsten Stufe der Skala. Die Bewertung
bezieht sich auf die Greedy-Stichprobe und stammt
von einer einzelnen Bewertungsinstanz.
[Medium-Bewertungsbogen und Ergebnisse](https://github.com/SirGator/Nerva-Token/blob/dfc54d5/docs/benchmarks/scale-training.md)

Der direkte Textvergleich unterstützt jetzt denselben
reproduzierbaren Sampler für NERVA und Transformer.
Die Medium-Archive werden mit Temperatur 0,8 und
drei Basis-Seeds auf denselben 24 Prompts ausgewertet.
Im CLI-Test lieferten gleiche Seeds dieselben und
ein anderer Seed andere Fortsetzungen.
[Gepaartes Sampling auf vorhandenen Checkpoints](https://github.com/SirGator/Nerva-Token/blob/fdac2de/docs/benchmarks/scale-training.md)

Die erste vollständige Medium-Sampling-Stichprobe auf 24
Prompts ergab bei Basis-Seed 73 für NERVA 23 und für den
Transformer 35 wiederholte Zeichen-Vierergruppen. Bei
Greedy waren es 39 und 979. Die vollständige Stichprobe
über drei Seeds ist unten dokumentiert. Das Prüfwerkzeug verlangt identische
Decoding-Einstellungen und vollständige Promptpaare.
[Erste Medium-Sampling-Messung](https://github.com/SirGator/Nerva-Token/blob/b86b9d3/docs/benchmarks/scale-training.md)

Bei der Baby-1-Zieltextaufgabe blieb nach dem ersten
Positionswechsel die sichtbare Nutzung im Textarm auf
Schreiben und im Arm mit Feldern auf Zeichnen und Folge
beschränkt. Beide hatten nach fünf Modellminuten null
Zielsendungen.
[Baby-1-Messung nach fünf Minuten](https://github.com/SirGator/NERVA_Modell/blob/9be51f8/research/baby1_workbench/LONG_RUN.md)

Die Small-Folgeprobe trainiert mit denselben
dokumentinternen Abschnitten zu 1.024 Zielübergängen.
Bei einem Arm bleibt der Zustand alle 256 Übergänge
erhalten, beim anderen wird er zurückgesetzt. Die
Gradienten enden an denselben Grenzen. Beide
Arme setzen den Checkpoint aus Update 8.192 für
262.144 zusätzliche Zielübergänge fort.
[Trainingsvergleich zur Zustandsübernahme](https://github.com/SirGator/Nerva-Token/blob/616e540/docs/benchmarks/scale-training.md)

Die Medium-Sampling-Stichprobe ist mit drei Seeds
abgeschlossen. NERVA wiederholte 58 von 4.392
Zeichen-Vierergruppen, der Transformer 101. Die
Greedy-Raten lagen bei 2,66 und 66,87 Prozent,
die Sampling-Raten bei 1,32 und 2,30 Prozent.
Beide Modelle trafen null von 72 erwarteten
Erstwörtern.
[Alle Medium-Sampling-Fortsetzungen](https://github.com/SirGator/Nerva-Token/blob/c7bb18d/docs/benchmarks/scale-training.md)

Die gepaarte Small-Probe mit und ohne Zustandsreset
ist abgeschlossen. Der Testverlust unterschied sich
je Buch um weniger als 0,0001 Nats pro Token. Beide
Arme zeigten an den geprüften Grenzen ab 16
Historientokens dieselben Verluste bis zur
ausgegebenen Genauigkeit. Die Folgeprobe vergleicht
jetzt Mehrskalen-Gedächtnis und Fenster-Attention
mit einer Nullmix-Kontrolle unter dem 256er-
Trainingsbudget des Sprachmodells.
[Small-Ergebnis und Readout-Versuchsplan](https://github.com/SirGator/Nerva-Token/blob/ef2f9f9/docs/benchmarks/scale-training.md)

Baby-1 besitzt einen optionalen nativen Modus mit
lokaler Motoranpassung. Nach einer gewählten
Motoraktion erhält deren Gruppe im nächsten Schritt
einen hemmenden Eingang. Der lokale Ereignisplan
speichert ihn gemeinsam mit dem Modellzustand.
Ein gepaarter VM-Lauf vergleicht den Modus mit
unveränderter Aktionswahl nach 2.500 und 25.000
Schritten. Der Verhaltenseffekt steht noch aus.
[Native Motoranpassung und Versuchsaufbau](https://github.com/SirGator/NERVA_Modell/blob/03afded/research/baby1_workbench/LONG_RUN.md)

Die Readout-Folgeprobe auf Small ist abgeschlossen.
Fenster-Attention und Mehrskalen-Gedächtnis
verbesserten den Verlust gegenüber der Nullmix-
Kontrolle. Attention profitierte an den geprüften
Grenzen messbar von 256 statt 16 Historientokens.
Der Small-Export vor dem gemeinsamen Nachtraining
erreichte dennoch auf beiden Testbüchern den
geringsten Verlust.
[Small-Readout-Ergebnisse](https://github.com/SirGator/Nerva-Token/blob/0a72b1f/docs/benchmarks/scale-training.md)

Mehrskalen- und assoziative Readouts unterstützen jetzt
Nachtraining auf einem Prädiktionssuffix mit eingefrorenem
Backbone. Vokabularprojektion und Retention bleiben
trainierbar. Der gepaarte Small-Lauf mit Nullmix-Kontrolle
verwendet denselben Ausgangscheckpoint und dieselben
Trainingsfenster wie die vorherige Readout-Probe.
[Readout-Nachtraining mit festem Backbone](https://github.com/SirGator/Nerva-Token/blob/8b6ddf0/docs/benchmarks/scale-training.md)

Die Readout-Folgeprobe mit eingefrorenem Backbone ist
abgeschlossen. Mehrskalen-Gedächtnis und projizierter
assoziativer Speicher verbesserten gegenüber der
Nullmix-Kontrolle beide Testverluste. Der
Ausgangscheckpoint blieb auf Validierung und beiden
Testbüchern vorn.
[Ergebnisse der eingefrorenen Readouts](https://github.com/SirGator/Nerva-Token/blob/e1f04d6/docs/benchmarks/scale-training.md)

Die Inferenzmessung auf den drei trainierten
Größen läuft auf CPU und CUDA. Der Profiler
protokolliert Eingabe-IDs und Text, um dieselbe
Promptstichprobe über alle Modellarchive prüfen
zu können. Die Prozessmessung erfasst neben
Durchsatz und Latenz die sichtbare GPU-
Speicherbelegung.
[Versuchsaufbau für die Inferenzmessung](https://github.com/SirGator/Nerva-Token/blob/f7a7eaf/docs/benchmarks/scale-training.md)

Alle drei Baby-1-Arme im gepaarten Lauf für Seed 90602
erreichten 19 Minuten Modellzeit. Zwischen Minute 10
und 19 kam der plastische Arm ohne Klick und ohne
sichtbare Funktionsnutzung aus. Der Zufallsarm
erzielte 2.659 sichtbare Aufrufe und nutzte alle zwölf
bereits beobachteten Funktionen erneut. Die
Einstundenläufe und der getrennte Versuch zur nativen
Motoranpassung laufen weiter.
[Baby-1-Vergleich bis Minute 19](https://github.com/SirGator/NERVA_Modell/blob/73bc940/research/baby1_workbench/LONG_RUN.md)

Die gepaarte CPU-/CUDA-Inferenzmessung ist für alle
drei Größen abgeschlossen. Bei 16 Spuren erzielte
CUDA rund 2.530, 454 und 106 Tokens pro Sekunde
für Small, Medium und Large. Alle Konfigurationen
erzeugten dieselben Tokens wie die jeweilige
serielle CPU-Referenz. Die höchste in der
Prozessabtastung sichtbare GPU-Belegung lag bei
138 MiB je Profil. Eine getrennte Messung der
Backbone- und Projektionszeiten läuft.
[CPU-/CUDA-Messwerte und Komponentenprofil](https://github.com/SirGator/Nerva-Token/blob/3c30710/docs/benchmarks/scale-training.md)

Die erste Minute mit nativer Baby-1-Motoranpassung ist
geprüft. Blockierte Bewegungen sanken von 2.451 auf
fünf, sichtbare Aufrufe stiegen von eins auf 1.036.
Vier Funktionen wurden sichtbar genutzt, davon
entfielen 1.020 Aufrufe auf Farben. Die Messung
liegt vor dem ersten Positionswechsel und prüft
noch keine spätere Wiederverwendung.
[Gepaarte Baby-1-Messung mit Motoranpassung](https://github.com/SirGator/NERVA_Modell/blob/e6916c1/research/baby1_workbench/LONG_RUN.md)

Die profilierte Vokabularprojektion lief bei Large
jetzt verteilt über mehrere CPU-Worker. Bei 16
Spuren sank ihre gemessene Zeit von rund 3,2
Sekunden auf 0,85 Sekunden pro Batch. Der
End-to-End-Durchsatz stieg auf rund 186 Tokens
pro Sekunde mit CPU- und 189 mit CUDA-Backbone.
Die erzeugten Tokens blieben exakt gleich.
[Large-Projektionsmessung](https://github.com/SirGator/Nerva-Token/blob/d5b4fd2/docs/benchmarks/scale-training.md)

Baby-1s Journalbudget wurde für die 24-Stunden-Phase
auf 8 GiB erhöht. Die Hochrechnung aus einem
committeten 57.500-Schritte-Checkpoint ergab
rund 2,23 GiB und lag damit über dem alten Limit.
Die bestehende Schritt- und Checkpoint-Folge passt
mit konservativ begrenzter Eintragslänge in das
neue Budget. Der Auditbericht für bereits
gespeicherte Messpunkte blieb byteidentisch.
[Journalbudget für Baby-1-Langläufe](https://github.com/SirGator/NERVA_Modell/blob/91cf6d9/research/baby1_workbench/LONG_RUN.md)

Medium mit Seed 37 bestätigte den niedrigeren
Testverlust gegenüber der kalibrierten Transformer-
Referenz auf beiden Testbüchern. Der NERVA-Export
stimmte mit dem Abschlusscheckpoint überein. Alle
24 Greedy-Promptpaare wurden ausgewertet. Seed 91
bestätigte den niedrigeren Testverlust auf beiden
Büchern. Die Bigramm-Referenz blieb bei allen drei
Seeds vorn. Die CUDA-Fortsetzung ab Update 512
lädt die Trainingsarchive beider Modelle von Seed 91
und verwendet dieselben Fenster bis Update 4.096.
[Medium-Replikation mit Seed 91](https://github.com/SirGator/Nerva-Token/blob/007f154/docs/benchmarks/scale-training.md)

Bei Medium senkte Sampling über drei Trainingsseeds
die Wiederholungsrate des Transformers von 53,8–66,9 %
auf 1,9–2,5 %. Bei NERVA lag die Sampling-Rate zwischen
1,3 % und 1,9 %. In der modellgestützten Blindprüfung
von zwölf gepaarten Sampling-Ausgaben erhielt keine
Fortsetzung einen Punkt für den Zusammenhang mit
dem Prompt. Eine unabhängige menschliche Bewertung
steht aus.
[Samplingmessung und Bewertungsbogen](https://github.com/SirGator/Nerva-Token/blob/0a134b2/docs/benchmarks/scale-training.md)

Beide Baby-1-Zieltextoberflächen wurden für den
plastischen und den eingefrorenen Arm bis zehn
Minuten Modellzeit ausgewertet. Kein Arm sendete
oder restaurierte den Zieltext. Die eingefrorene
Farbfeldkontrolle entdeckte fünf Funktionen und
rief die Zählfunktion später erneut auf. Die
vollständige Auswertung ergab in beiden
Zufallskontrollen je fünf Zieltexttreffer. Keiner
folgte auf das Wiederherstellen der passenden Notiz.
[Zieltext-Audit](https://github.com/SirGator/NERVA_Modell/blob/faeb606/research/baby1_workbench/LONG_RUN.md)

Im separaten Motoranpassungsversuch brach der
Vergleichsarm nach Verlust der aktiven Gastoberfläche
ab, der 5.000-Schritte-Checkpoint blieb erhalten.
Beide Arme wurden bei 5.000 Schritten erneut gemeinsam
geprüft. Die Motoranpassung erreichte 2.286 sichtbare
Funktionsaufrufe und fünf blockierte Bewegungen. Die
native Losregel erreichte einen Aufruf und 4.951
blockierte Bewegungen. Die Prüfung bestätigte für
keinen der beiden Arme gezielte Wiederverwendung.
Ein Vorteil gegenüber Zufall bleibt offen.
[Audit nach zwei Modellminuten](https://github.com/SirGator/NERVA_Modell/blob/fd88834/research/baby1_workbench/LONG_RUN.md)
[Baby-1-Zieltextläufe und Wiederaufnahme](https://github.com/SirGator/NERVA_Modell/blob/62a037e/research/baby1_workbench/LONG_RUN.md)

Der private Offline-Gast von Baby-1 startet mit
deaktivierter Leerlaufabschaltung in Xorg und ohne
die beiden zuvor geprüften Energie- und Sperrdienste.
Die Aktionsfreigabe prüft weiterhin die aktive
Gastoberfläche. Ein VM-Funktionstest mit Neustart
bei Schritt 12 erreichte Schritt 24. Die
Leerlaufprobe im frischen Gast lieferte gültige
Bilder an allen Messpunkten bis Sekunde 720.
Daraufhin startete der Vergleich von Losregel und
Motoranpassung in zwei frischen Gästen mit derselben
Gastkonfiguration. Beide Arme laufen für Seed 90602
bis zum gemeinsamen Explorationsendpunkt bei
25.000 Schritten.
[Startkonfiguration und VM-Prüfung](https://github.com/SirGator/NERVA_Modell/blob/aa561d4/research/baby1_workbench/LONG_RUN.md)

Im frischen Vergleich bestätigte das gemeinsame Audit
bei 5.000 Schritten erneut 2.286 sichtbare Aufrufe mit
Motoranpassung und einen mit Losregel. Die Losregel
lieferte bei Schritt 7.250 nach 637,759 Sekunden noch
ein gültiges Gastbild und überschritt damit die
beiden früheren Ausfallzeiten im aktiven Lauf.
[Audit und Gastbild im laufenden Modellversuch](https://github.com/SirGator/NERVA_Modell/blob/12f42b0/research/baby1_workbench/LONG_RUN.md)

Der gepaarte Small-Fortsetzungslauf ab Update 8.192
prüfte die Zustandsweitergabe zwischen BPTT-Abschnitten.
Der maximale Unterschied über die abschließende
Validierung und beide Testbücher betrug 0,000082 Nats
pro Token. Die Horizontmessung für diesen Seed zeigte
ab 16 Historientokens keinen weiteren Verlustgewinn.
Dieser Befund gilt für die getestete Modell- und
Trainingskonfiguration.
[Small-Zustandsvergleich](https://github.com/SirGator/Nerva-Token/blob/1fbc8c8/docs/benchmarks/scale-training.md)

Die vorhandene Kontraktionsschranke wurde auf drei
trainierte Small-Exporte angewandt. Unter identischen
Eingaben und identischem Rauschen begrenzt sie für
Update 13.312 die verbleibende Zustandsdifferenz nach
16 gemeinsamen Tokens auf 2,15 % in reeller Arithmetik.
Die beiden zugehörigen Lean-Module wurden gebaut.
[Small-Stabilitätsmessung](https://github.com/SirGator/Nerva-Token/blob/059c140/docs/benchmarks/scale-training.md)

Small erreichte mit Seed 17 insgesamt 16.384 Updates
und 8.388.608 vorhergesagte Tokens pro Modell. Der
parametergleiche Transformer erzielte am letzten
Trainingsstand auf beiden Testbüchern den niedrigeren
Verlust. Die vollständige Validierung wählte den
NERVA-Checkpoint bei Update 13.312. Auch bei gleichem
Budget an diesem Checkpoint lag die Transformer-
Referenz auf beiden Testbüchern vorn. Die verblindete
Sampling-Stichprobe zeigte einzelne verständliche
Teilsätze und kurze Promptanschlüsse. Keine der
acht Fortsetzungen je Modell war durchgehend
zusammenhängend. Bei derselben Updatezahl bestätigte
Seed 37 den niedrigeren Testverlust des Transformers
und die geringere Wiederholungshäufigkeit bei NERVA.
Die verblindete Stichprobe ergab bei Seed 37 keinen
Unterschied im Zusammenhang der Fortsetzungen.
[Small-Abschlussvergleich und Bewertung](https://github.com/SirGator/Nerva-Token/blob/2c3ceae/docs/benchmarks/scale-training.md)

Das gemeinsame Baby-1-Audit aus vier identischen
Gastkonfigurationen bestätigte bei Schritt 2.500
1.036 sichtbare Aufrufe über vier Funktionen mit
Motoranpassung. Die Zufallskontrolle erreichte 321
Aufrufe über sechs Funktionen. Kein Arm erfüllte
an diesem Messpunkt das Wiederverwendungskriterium.
[Baby-1-Vergleich mit Zufallskontrolle](https://github.com/SirGator/NERVA_Modell/blob/6cdc55d/research/baby1_workbench/LONG_RUN.md)

Alle vier Baby-1-Arme bestanden das Audit bei 25.000
Schritten. Die native Motoranpassung erzielte 8.204
Aufrufe über fünf Funktionen, die Zufallskontrolle
3.105 Aufrufe über zwölf Funktionen. Alle vier Journale
bestätigen die Wiederaufnahme nach diesem Checkpoint.
Das gemeinsame Ziel liegt bei 150.000 Schritten.
[Explorationsbericht und Stundenlauf](https://github.com/SirGator/NERVA_Modell/blob/186cd99/research/baby1_workbench/LONG_RUN.md)

Die Vokabularprojektion im gepackten Trainingspfad
wurde auf mehrere CPU-Arbeiter verteilt. Im Large-
Benchmark mit einem Trainingsfenster sank die
mediane Updatezeit von 5,999 s auf 5,230 s bei
gleichem protokolliertem Trainingsverlust.
[Large-Trainingsbenchmark](https://github.com/SirGator/Nerva-Token/blob/27e85b7/docs/benchmarks/scale-training.md)

Bei Medium ergaben zwei CPU-Updates am Stück und
die Wiederaufnahme nach dem ersten Update
byteidentische Endarchive für beide Modelle.
Das erste gepaarte Archiv der längeren CUDA-
Fortsetzung wurde bei Update 768 geschrieben.
[Medium-Wiederaufnahmeprüfung](https://github.com/SirGator/Nerva-Token/blob/679f562/docs/benchmarks/scale-training.md)

Medium mit Seed 91 unterschritt bei Update 1.024
auf beiden Testbüchern den Verlust der Bigramm-
Referenz. Der kalibrierte Transformer lag auf
Buch 16 ebenfalls darunter. Seed 37 bestätigte den
NERVA-Vorsprung auf Buch 16. Auf Buch 55 hatte der
Transformer mit diesem Seed den niedrigeren Verlust.
Bei Update 1.536 lagen für Seed 91 beide Modelle
unter dem Bigramm-Verlust. NERVA lag auf beiden
Testbüchern vor der Transformer-Referenz und traf
im Sampling eines von 24 erwarteten Erstwörtern.
[Medium-Zwischenstände und Replikation](https://github.com/SirGator/Nerva-Token/blob/101e953/docs/benchmarks/scale-training.md)

Bei Small, Medium und Large entsprach der
vollständig geladene BPE-Tokenizer derselben
Token-ID-Zuordnung. Auf je 64 identischen
Testpositionen pro Buch änderte sich der Verlust
bei keinem der drei geprüften Exporte zwischen
16 und 2.048 Historientokens. Die Messung
verwendete Checkpoints mit unterschiedlichen
Trainingsbudgets.
[Tokenizer- und Horizontprüfung](https://github.com/SirGator/Nerva-Token/blob/9cd531e/docs/benchmarks/scale-training.md)

Das Framework hält für große, gepackte CUDA-
Projektionen die Gewichte auf der GPU und
berechnet dort den Vorwärtslauf sowie die
Eingabegradienten des Ausgabekopfs. Ein
Large-Update mit zwei Fenstern ergab
byteidentische Modell- und Trainingsarchive
gegenüber der parallelen Host-Projektion.
Im gemessenen Zweifenster-Benchmark blieb
der vollständige CPU-Updatepfad schneller.
[Large-Archivprüfung und Trainingsbenchmark](https://github.com/SirGator/Nerva-Token/blob/75e88e4/docs/benchmarks/scale-training.md)

Alle vier Arme des Baby-1-Motorversuchs
bestanden das erste gemeinsame Audit nach der
Wiederaufnahme. Zwischen Schritt 25.000 und
30.000 waren es elf Aufrufe über drei zuvor
beobachtete Funktionen mit Motoranpassung
und 587 über zwölf Funktionen mit Zufall.
Der ursprüngliche Dreiervergleich erreichte in allen
Armen 150.000 Schritte. Nach der Exploration erzielten
der plastische und der eingefrorene Arm keine Aufrufe.
Die Zufallskontrolle erreichte 15.001 Aufrufe und nutzte
alle zwölf zuvor beobachteten Funktionen erneut.
Der Vierarmvergleich mit Motoranpassung läuft weiter.
[Stundenaudit und Wiederaufnahme](https://github.com/SirGator/NERVA_Modell/blob/2a0af8b/research/baby1_workbench/LONG_RUN.md)

Der Large-Lauf erreichte das gemeinsame Budget von
262.144 Trainingsübergängen. Sein nach Validierung
gewählter Export entspricht bytegenau dem Kandidaten
bei Update 1.024. Bei diesem Budget lagen Small und
Medium auf beiden Testbüchern jeweils vor ihrer
Transformer-Referenz. Bei Large lag der Transformer
vorn. Die Bigramm-Referenz erreichte die niedrigsten
Verluste. Alle Modelle nutzten denselben BPE-Tokenizer
und Kontext 256. Lernraten, Batchgrößen und
Rechenaufwand unterschieden sich über die Größen.
[Größenvergleich am gemeinsamen Tokenbudget](https://github.com/SirGator/Nerva-Token/blob/97035fe/docs/benchmarks/scale-training.md)

Die gepackte CUDA-Projektion berechnet nun auch die
Gewichtsgradienten pro Spur auf dem Gerät. Die
Archive eines gepaarten Large-Updates blieben
byteidentisch. Im Large-Benchmark mit zwei, vier und
acht Fenstern blieb die CPU am jeweiligen Batchpunkt
schneller als CUDA. Biasgradienten und Optimierer
laufen auf dem Host.
[Large-Batch- und Archivvergleich](https://github.com/SirGator/Nerva-Token/blob/0421102/docs/benchmarks/scale-training.md)

Der Baby-1-Motoranpassungsversuch zeigte einen
Zweierzyklus über 2.500 Schritte mit verfügbaren
Ausweichquoren. Der Intervallbericht erfasst diese
Quoren aus dem Journal. Ein zusätzlicher
Kontrollarm mit Host-Pendelregel nutzt dieselbe
Motoranpassung und dieselbe Gastkonfiguration.
Die Verhaltenswirkung wird bis zur gemeinsamen
Explorationsgrenze geprüft.
[Baby-1-Zyklusaudit und Kontrollarm](https://github.com/SirGator/NERVA_Modell/blob/e073958/research/baby1_workbench/LONG_RUN.md)

Die erste Large-Testreihe umfasst Greedy und drei
Sampling-Seeds auf denselben 24 unbekannten Prompts.
Unter Greedy erschien die häufigste Wortfolge von
NERVA in 22 Fortsetzungen. Unter Sampling teilten
keine zwei Ausgaben desselben Seeds eine Fünfwortfolge.
Bei acht verblindet bewerteten Sampling-Paaren war
keine Fortsetzung durchgehend verständlich oder
zusammenhängend. Derselbe Large-Checkpoint und der
parametergleiche Transformer werden bis zum
doppelten anfänglichen Tokenbudget weitertrainiert.
[Large-Generierung und Fortsetzung](https://github.com/SirGator/Nerva-Token/blob/7cda320/docs/benchmarks/scale-training.md)

Die Medium- und Large-Kontexttauschprobe verwendete
für beide Größen dieselben Zielpositionen wie Small.
Das Vorzeichen des Vorteils für das eigene Präfix
wechselte zwischen den beiden Testbüchern. Jeweils
24 und 48 Präfixtokens ergaben dieselben
protokollierten Einzelverluste. Der folgende
Medium-Vergleich hält den Backbone fest und
vergleicht Mehrskalen-Gedächtnis, assoziativen
Speicher und eine Nullmix-Kontrolle.
[Kontexttausch und Gedächtnisvergleich](https://github.com/SirGator/Nerva-Token/blob/a4a6606/docs/benchmarks/scale-training.md)

Der kombinierte INT8-Export verkleinerte das geprüfte
Large-Archiv um 63,1 %. Bei Kontext 256 änderten sich
die Testverluste um höchstens 0,000211 Nats pro
Token. Die parallele zeilenweise Vokabularprojektion
steigerte den INT8-Durchsatz von rund 93 auf
147 bis 151 Tokens pro Sekunde. Die vollständigen
Verlusttabellen blieben byteidentisch. Der zuvor
gemessene FP32-Pfad erzielte einen höheren Durchsatz.
[INT8-Verlust und Inferenzprofil](https://github.com/SirGator/Nerva-Token/blob/bf7d699/docs/benchmarks/scale-training.md)

Baby-1s Audit erfasst stationäre Aktionsschleifen
zusätzlich zu Positionszyklen. Der Arm mit
Hostregeln zeigte 5.000 stationäre Klick-
Tastenwechsel in Folge. Der neue native
Vergleich untersucht Hemmung über einen oder
zwei Schritte. Am ersten gemeinsamen Checkpoint
verkürzte die zweistufige Hemmung die
Positionsalternation und verringerte die Zahl
sichtbarer Funktionsaufrufe von 1.036 auf drei.
Die Wirkung bis zur Explorationsgrenze bleibt offen.
[Stationäre Schleifen und native Hemmung](https://github.com/SirGator/NERVA_Modell/blob/6a3b07e/research/baby1_workbench/LONG_RUN.md)

### Gemeinsamer Stand nach dem Medium-Replikat und der Baby-1-Modellstunde

Medium erzielte in zwei Seeds auf beiden Testbüchern
einen niedrigeren Verlust als der jeweilige Transformer.
Im Stichprobentest von Seed 37 verfehlten beide Modelle
alle 24 erwarteten Erstwörter. Large lag bei 327.680
Trainingsübergängen auf beiden Büchern hinter dem
Transformer und der Bigramm-Referenz. Die gepaarte
Large-Fortsetzung übernahm den neueren CUDA-Build am
gespeicherten Checkpoint. Modell- und Trainingsarchiv
des NERVA-Kandidaten wurden dabei bytegenau reproduziert.
[Medium-Replikat und CUDA-Übergabe](https://github.com/SirGator/Nerva-Token/blob/025eb47/docs/benchmarks/scale-training.md)
[Large-Testverluste](https://github.com/SirGator/Nerva-Token/blob/e72a591/docs/benchmarks/scale-training.md)

Die Kontrolle mit kaltem Präfix ergänzt den gepaarten
Medium-Gedächtnisvergleich. Sie variiert den Startzustand
während des Readout-Trainings bei gleichen Zielübergängen.
Die Auswertung nutzt identische Testpositionen über
drei Historienlängen.
[Versuchsaufbau der Präfixkontrolle](https://github.com/SirGator/Nerva-Token/blob/a3b70d9/docs/benchmarks/scale-training.md)

Baby-1 und beide Kontrollen schlossen eine Modellstunde
ab. In den 50 Minuten nach der Exploration rief der
plastische Arm keine Funktion auf. Der eingefrorene Arm
blieb ebenfalls bei null. Der Zufallsarm erreichte
15.001 Aufrufe und rief alle zwölf zuvor beobachteten
Funktionen erneut auf. Das Wiederverwendungsziel bleibt
offen. Alle drei Arme setzten von ihren Stunden-Snapshots
zum Sechs-Stunden-Messpunkt fort.
[Stundenvergleich](https://github.com/SirGator/NERVA_Modell/blob/2a0af8b/research/baby1_workbench/LONG_RUN.md)
[Fortsetzung aus den Snapshots](https://github.com/SirGator/NERVA_Modell/blob/a97f078/research/baby1_workbench/LONG_RUN.md)

Die gepackte Large-Greedy-Generierung verwendet die
vorhandene CUDA-Vokabularprojektion. Im A/B-Profil
mit 16 Anfragen stieg der CUDA-Durchsatz von 206
auf 290 generierte Tokens pro Sekunde. Die Tokenfolgen
waren identisch. Der Messwert gilt für den geprüften
FP32-Checkpoint und diese Batchgröße.
[Large-Generierungsprofil](https://github.com/SirGator/Nerva-Token/blob/fdc9586/docs/benchmarks/scale-training.md)

Die Medium-Präfixkontrolle zeigte einen niedrigeren
Testverlust mit Mehrskalen-Readout bei kaltem und
warmem Trainingspräfix. Die Verlängerung der Historie
von 16 auf 2.048 Tokens hatte bei beiden Armen je
nach Testbuch entgegengesetzte Effekte. Die
Historienprobe umfasste 64 feste Ziele pro Buch.
[Ergebnisse der Präfixkontrolle](https://github.com/SirGator/Nerva-Token/blob/965c9a7/docs/benchmarks/scale-training.md)

Beim ersten gemeinsamen Checkpoint der Baby-1-
Sechs-Stunden-Fortsetzung hatten der plastische
und der eingefrorene Arm seit dem Stunden-Snapshot
keine sichtbaren Funktionsaufrufe. Die Zufallskontrolle
rief in denselben zehn Modellminuten alle zwölf
zuvor beobachteten Funktionen auf.
[Audit nach Wiederaufnahme](https://github.com/SirGator/NERVA_Modell/blob/a1b08df/research/baby1_workbench/LONG_RUN.md)

Medium mit Seed 91 lag bei Update 2.816 auf beiden
Testbüchern vor dem parametergleichen Transformer.
Bei drei Sampling-Seeds entstanden je Modell 72
Fortsetzungen. In acht verdeckt bewerteten Paaren
enthielten vier NERVA-Ausgaben verständliche
Teilpassagen. Alle 16 Ausgaben blieben beim
Zusammenhang unter der ersten Bewertungsstufe.
Die gepaarte Replikation mit Seed 37 setzt beide
Archive bis zum gleichen Trainingsbudget fort.
[Medium-Generierung und Bewertungsbogen](https://github.com/SirGator/Nerva-Token/blob/b5f5d85/docs/benchmarks/scale-training.md)
[Fortsetzung von Seed 37](https://github.com/SirGator/Nerva-Token/blob/ea07895/docs/benchmarks/scale-training.md)

Bei Baby-1 lagen bewegende Alternativen im
plastischen Arm in 17.815 blockierten Schritten
höchstens 15 µs hinter dem frühesten Quorum.
Der gepaarte VM-Versuch vergleicht exakte
Gleichstände mit diesem Zeitfenster bei gleicher
lokaler Lernkonfiguration. Der Lauf prüft, ob die
zusätzlichen Auswahlmöglichkeiten im geschlossenen
Sensory-Kreislauf mehr Funktionsnutzung ermöglichen.
[Quorumsanalyse und Versuchsmodus](https://github.com/SirGator/NERVA_Modell/blob/c7d3a4f/research/baby1_workbench/LONG_RUN.md)

Die gepackte CUDA-Auswertung nutzt die gemeinsame
Vokabularprojektion jetzt auch zum Bewerten von
Testfenstern. Bei Kontext 256 und vier Spuren
stieg der Durchsatz am Large-Checkpoint von 117
auf 379 bewertete Tokens pro Sekunde. Die Treffer
stimmten mit der seriellen CPU-Referenz überein.
Der maximale Verlustabstand lag unter 0,000001
Nats pro Token.
[Auswertungsprofil bei Kontext 256](https://github.com/SirGator/Nerva-Token/blob/db7ba86/docs/benchmarks/scale-training.md)

Bei Update 2.048 bestätigte der zweite Medium-
Trainingsseed den niedrigeren Testverlust gegenüber
dem parametergleichen Transformer auf beiden
Büchern. Large verbesserte sich bei Update 1.536
auf beiden Büchern und blieb hinter Transformer
und Bigramm. In der verdeckt bewerteten Large-
Stichprobe erhielt keine der 16 Fortsetzungen
Punkte für Verständlichkeit oder Zusammenhang.
[Medium-Replikation und Large-Textbewertung](https://github.com/SirGator/Nerva-Token/blob/9951660/docs/benchmarks/scale-training.md)

Der abgeschlossene Baby-1-Schwellenvergleich
zeigte mit langsamer Motorschwelle eine breitere
Funktionsauswahl bei weniger Aufrufen und mehr
blockierten Bewegungen. Die beiden Zehn-Minuten-
Versuche mit vorgegebenem Zieltext ergaben
keine Zielsendung im plastischen Arm. In beiden
Versuchen sendete die Zufallskontrolle den Zieltext
je fünfmal. Die vollständige Folge mit
Wiederherstellung blieb in allen Armen offen.
[Motorschwellenvergleich](https://github.com/SirGator/NERVA_Modell/blob/d80f82f/research/baby1_workbench/LONG_RUN.md)
[Zieltextversuche](https://github.com/SirGator/NERVA_Modell/blob/dbb8833/research/baby1_workbench/LONG_RUN.md)

### Regressionen für CUDA-Projektion und Zustandsverarbeitung

Auf dem veröffentlichten Quellstand von NERVA
`2af6f4a` und NERVA Token `c706917` bestanden
alle 13 CUDA-Integrationstests des Frameworks.
Das Token-Repository bestand 115 reguläre Tests
mit CUDA- und Checkpoint-Features sowie alle
sechs separat ausgeführten GPU-Tests. Diese
prüfen unter anderem Trainingscheckpoint-Replay,
kompakte Archive und Attention auf CUDA. Der
Teststand wurde für Quellcode, Tests und Beispiele
gegen die beiden Git-Stände abgeglichen.

In NERVA Math `2cd3cb4` baute das Modul
`Token.Memory.InputSensitivity` erfolgreich.
Das Lean-Prüfprogramm zur begrenzten
Sensory-Interventionsregel akzeptierte sieben
aufgezeichnete Entscheidungen mit einer
Intervention. Die Prüfung umfasst die
formalisierte Regel und den zugehörigen
Replay, keine Aussage zum Lernerfolg in der VM.

### Gemeinsame Quellgates für Soft und Sparse Routing

Ein komponentenweises Profil der gepackten Large-
Auswertung ordnete 13,556 s der Übernahme der
Zustandsübergänge und der Gateberechnung zu.
Für Soft und Sparse Routing mit mehr Kanten als
Neuronen berechnet das Framework den Basisgatewert
jetzt einmal pro Quellneuron. Kantenbezogene
Aktivierung, Modulation, Schwellen und Budgets
werden weiter auf dieselben Werte angewendet.

Am Large-Checkpoint bei Update 1.536 wurden beide
Testdateien mit Kontext 256 erneut ausgewertet.
Die Gesamtlaufzeit sank von 21,884 s in der
instrumentierten Ausgangsmessung auf 12,562 s im
Median dreier Vergleichsläufe. Die Zustandsübernahme
und Gateberechnung benötigten im Median 4,034 s.
Die Testdateien mit Token- und Zeichenzählern
sowie Verlusten blieben byteidentisch. Die
Messung erfasst die Auswertung, keine Trainingsrate.

21 Tests der iterativen Runtime und alle
13 CUDA-Integrationstests bestanden. Der neue
Routingtest prüft Soft und Sparse Gates mit
deaktivierter Kante, Gate-Kanal und fehlendem
Quelloutput gegen direkt berechnete Referenzwerte.

Die Kantentabelle erfasst Gate-Kanäle einmal in
der bestehenden Kantenreihenfolge. So überspringen
Graphen ohne Gate-Kanäle den bisherigen Scan pro
Schritt. Graphen mit Gate-Kanälen behalten dieselbe
Reihenfolge der Multiplikation.

Bei der CUDA-Auswertung beider Large-Testdateien
mit Kontext 256 sank der Median nach der
Quellgate-Optimierung nochmals von 12,441 auf
11,825 s. Gemessen wurden drei alternierende
A/B-Paare am Checkpoint bei Update 1.536.
Alle sechs Ergebnistabellen blieben byteidentisch.
Elf Routingtests bestanden.

### Skalierung und Zielverhalten in den integrierten Läufen

- **Token Medium.** Nach 2.097.152 Trainingsübergängen lag Seed 91
  auf beiden zurückgehaltenen Auszügen vor dem parametergleichen
  Transformer. Die verblindete Stichprobe enthielt drei
  verständliche NERVA-Teilpassagen und keine zusammenhängende
  Fortsetzung. Die gepaarte Fortsetzung auf 8.192 Updates
  hat beide Archive bei Update 4.096 übernommen.
  [Loss und Generierungsprüfung](https://github.com/SirGator/Nerva-Token/blob/dccbb28/docs/benchmarks/scale-training.md)
- **Token Large.** Nach 524.288 Trainingsübergängen lag Seed 17
  auf beiden Auszügen hinter der parametergleichen Referenz.
  Der Rückstand wuchs gegenüber dem vorigen Checkpoint.
  Die verblindete Stichprobe ergab bei beiden Modellen null
  Punkte für Verständlichkeit und Zusammenhang.
  [Large-Vergleich](https://github.com/SirGator/Nerva-Token/blob/52c49eb/docs/benchmarks/scale-training.md)
- **Sensory.** Der gepaarte Zieltextversuch unterscheidet sichtbare
  Funktionsaufrufe, exakte Zielsendungen und wiederhergestellte
  Zielsendungen. Zwischen Modellminute vier und sechs blieb der
  plastische Arm an der Positionsgrenze. Der Zufallsarm sendete
  den Zieltext einmal. Die vollständige Zielsequenz wurde in
  diesem Intervall in keinem der drei Arme beobachtet.
  [Baby-1-Zieltextversuch](https://github.com/SirGator/NERVA_Modell/blob/9a0395e/research/baby1_workbench/LONG_RUN.md)
- **Math.** Für ein festes inklusives Motor-Quorumsfenster
  formalisiert Lean die Trennbarkeit aufgezeichneter, klassifizierter
  Ereignisse. Eine passende Schwelle existiert genau dann, wenn
  zwischen dem spätesten gewünschten Ereignis und dem frühesten
  unerwünschten Ereignis eine strikte Lücke besteht.
  [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/0d6dd57/research/lean/Research/ActionChoice/QuorumWindow.lean)

Der Vierarm-Stundenlauf ist vollständig ausgewertet.
Im Intervall nach der Exploration erzielte die lokale
Motoranpassung 33 sichtbare Aufrufe und verwendete
drei zuvor beobachtete Funktionen erneut. Die Zufallskontrolle
erreichte 14.962 Aufrufe und alle zwölf Funktionen.
Rund 95 Prozent der Positionswechsel der Motoranpassung
waren Wiedereintritte in Zweierzyklen.
[Wiederverwendungsintervall](https://github.com/SirGator/NERVA_Modell/blob/911596e/research/baby1_workbench/LONG_RUN.md)

Im Sechs-Stunden-Lauf waren die aufgezeichneten Klick-Quoren
des plastischen Arms in einem Messintervall genau 22 µs
später als das erste Quorum. Der gepaarte 15/22-µs-Lauf
prüft die beobachtete Schwelle mit demselben Build und
derselben Zieltextaufgabe. Am ersten gemeinsamen Checkpoint
erzielten die Arme fünf beziehungsweise sechs sichtbare
Aufrufe und keine exakte Zielsendung.
[Vergleich der Quorumsfenster](https://github.com/SirGator/NERVA_Modell/blob/09ba4f4/research/baby1_workbench/LONG_RUN.md)

Medium mit Seed 91 bestätigte bei Update 4.096 den
Loss-Vorsprung auf beiden zusätzlichen Buchabschnitten.
Die Auswertung umfasste 77.364 Tokenübergänge und bleibt
auf die zwei bisherigen Testbücher beschränkt.
[Auswertung der langen Buchabschnitte](https://github.com/SirGator/Nerva-Token/blob/1ca0ff5/docs/benchmarks/scale-training.md)

Die Gate-Kantenindizierung wurde zusätzlich im Large-Training
geprüft. Zwei Builds mit und ohne Index übernahmen dasselbe
Trainingsarchiv bei Update 2.048 und verarbeiteten das
reguläre nächste Fenster mit 256 Zielübergängen auf CUDA.
Trainingsverlust, exportiertes Modell und Trainingsarchiv
nach Update 2.049 stimmten überein. Beide Archive wurden
byteweise verglichen. Die Messdaten liegen im lokalen
Verzeichnis `large-gate-index-training.d4n2m2cn`.
Die Laufzeit wird in weiteren Wiederholungen geprüft.

Medium bei Update 4.096 und Large bei Update 2.048
wurden auf 584 identischen Zielübergängen aus den
disjunkten Buchresten geprüft. Bei beiden Exporten sank
der Loss mit 16 Historientokens gegenüber dem leeren
Zustand. Bei 256 und 2.048 Historientokens blieb der
ausgegebene Wert gleich. Die berechnete Backbone-Schranke
bei gemeinsamen Eingaben und gemeinsamem Rauschen
ergibt nach 16 gemeinsamen Tokens höchstens 2,76 % der
anfänglichen Zustandsdifferenz für Medium und 0,331 %
für Large. Das ist eine Aussage über den Zustand
in reeller Arithmetik. Die Loss-Werte stammen aus der
Stichprobe der Testabschnitte.
[Historienmessung und Kontraktionsschranke](https://github.com/SirGator/Nerva-Token/blob/e7be9b9/docs/benchmarks/scale-training.md)

Die gepaarte Medium-Fortsetzung ab Update 4.096
prüft weitergereichten Zustand gegen Reset an denselben
Abschnittsgrenzen. Beide Arme trainieren auf denselben
1.024-Token-Fenstern. In der anschließenden Auswertung
werden gleiche Zielpositionen mit unterschiedlich langer
Historie verglichen.
[Kontrollierte Medium-Fortsetzung](https://github.com/SirGator/Nerva-Token/blob/fbd6cbe/docs/benchmarks/scale-training.md)

Die gemeinsamen Rust-Quellen, Tests, Beispiele und Cargo-
Manifeste wurden im isolierten Workspace mit Framework
`9d441e9` und Token `e7be9b9` gegen die jeweiligen
Git-Stände geprüft. Die Token-Suite mit CUDA und Checkpoint
bestand mit 115 regulären Tests. Alle sechs standardmäßig
übersprungenen GPU-Tests wurden separat ausgeführt und
bestanden. Das Framework bestand zusätzlich alle neun
GPU-Tests aus `cuda_compute`. Damit umfasst die Prüfung
unter anderem Training, Weitergabe des Inferenzzustands,
Archivladen und CPU/CUDA-Übereinstimmung.

### Integrierter Stand nach den CUDA- und Langpräfix-Vergleichen

- **Token-Training.** Medium bei Update 4.096 lag auf beiden
  Testauszügen in den Seeds 37 und 91 vor dem parametergleichen
  Transformer. Large bei Update 1.024 lag in beiden Seeds
  auf den zwei längeren Testabschnitten hinter Transformer
  und Bigramm. Bei Medium erhielt die Stichprobe von
  Update 5.120 durchgängig null Punkte für Zusammenhang.
  [Vergleiche und Textstichprobe](https://github.com/SirGator/Nerva-Token/blob/2535983/docs/benchmarks/scale-training.md)
- **CUDA-Durchsatz.** Der Medium-Head verwendet die vorhandene
  CUDA-Projektion. Die Rückwärtsrechnung für unabhängige
  Sequenzen läuft an BPTT-Fenstergrenzen parallel. Bei gepaarten
  Vier-Update-Vergleichen mit Kontext 256 und 1.024 stimmten
  Modell- und Optimiererarchive bytegenau überein. Im Vergleich
  mit Kontext 1.024 sank die Updatezeit von 19,621 auf 16,213 s.
  [Checkpoint- und Durchsatzmessung](https://github.com/SirGator/Nerva-Token/blob/4a4faa0/docs/benchmarks/scale-training.md#archivvergleich-%C3%BCber-vier-medium-updates-mit-parallelem-bptt)
- **Gedächtnis.** Die Weitergabe des üblichen Zustands über
  Abschnittsgrenzen brachte in der kontrollierten Stichprobe
  keinen messbaren Vorteil für ältere Präfix-Token. Der
  explizit langsame Zustand senkte bei 73 gemeinsamen Fenstern
  auf den disjunkten Buchabschnitten den mittleren Verlust
  gegenüber seinen eigenen 16-Token-Präfixen. Der mittlere
  Vorsprung vor der jeweils besten Kontrolle bei 2.048 Tokens
  lag bei 0,0012 und 0,0014 Nats pro Token. Die Wiederholung
  mit Seed 37 läuft.
  [Gepaarter Langpräfix-Vergleich](https://github.com/SirGator/Nerva-Token/blob/6746a52/docs/benchmarks/scale-training.md#langpr%C3%A4fixe-auf-den-disjunkten-abschnitten-bei-update-4224)
- **Sensory.** Der Zieltext-Stundenlauf ist auf 31 gemeinsame
  Modellminuten verifiziert. Im jüngsten Intervall riefen
  beide Modellarme keine Funktion auf. Die Zufallskontrolle
  erreichte 865 Aufrufe und sendete den exakten Zieltext
  dreimal. Die Wiederverwendung des Zieltexts aus dem
  Gedächtnis blieb in diesem Intervall aus.
  [Zieltext-Stundenlauf](https://github.com/SirGator/NERVA_Modell/blob/0c1465b/research/baby1_workbench/LONG_RUN.md#zieltext-bei-31-modellminuten)

### Verifikation der Trainings- und Langlaufänderungen

Für die Rust-Prüfung wurden die versionierten Quellen und
Cargo-Manifeste von Framework `9128dd4` und Token `98deaa7`
mit dem isolierten Test-Workspace byteweise abgeglichen.
Die Token-Suite mit `checkpoint,cuda` bestand mit 115
regulären Tests. Alle acht standardmäßig übersprungenen
Token-GPU-Tests bestanden in einem separaten Aufruf. Der
Framework-Test `cuda_compute` bestand mit 13 GPU-Tests.
Clippy mit `--all-targets --features checkpoint,cuda`
beendete den Lauf mit Warnungen.

Für Math `0d6dd57` wurden `NERVA`, `Token` und
`Research.ActionChoice.QuorumWindow` aus einem sauberen
Quellstand gebaut. Ein erster Token-Build endete mit
Platzmangel im Host-Tmpfs. Nach dem Wechsel auf das
Workspace-Dateisystem waren alle drei Lean-Ziele erfolgreich.

Dasselbe volle Tmpfs unterbrach sieben Sensory-Arme.
Sie wurden von ihren verifizierten Checkpoints mit den
bisherigen Modellbinaries auf dem Workspace-Dateisystem
fortgesetzt. Die weiterführenden 24-Stunden- und
Replikationsläufe sind wieder an die Vorgänger-Endpunkte
gebunden. Die Sensory-Tests des Storage-Fixes bestanden
mit 34 Tests.
[Wiederaufnahmebericht](https://github.com/SirGator/NERVA_Modell/blob/0c5ee61/research/baby1_workbench/LONG_RUN.md#wiederaufnahme-nach-vollem-tempor%C3%A4rem-dateisystem)

### Token-Architekturforschung und gruppierte Zeitkonstanten

Die Token-Bestandsaufnahme ordnet vorhandene neuronale und synaptische
Mechanismen, Referenzen, Sitzungsinvarianten und die Prioritäten P0 bis P5
den aktuellen Implementierungen und Befunden zu. Die erste P1-Messung
friert vier Medium-Exporte ein und verändert an denselben Zielpositionen
nur die Länge des gemeinsamen Suffixes beim Präfixtausch.
[Forschungsprogramm](https://github.com/SirGator/Nerva-Token/blob/eb79789/docs/architecture-research.md)

Für den isolierten diagonalen Speicher begrenzt Lean den kumulierten
Fehler bei einer abweichenden Retention. Die Schranke verwendet
die Breite des Intervalls für Eingaben und Referenzzustand, die
Abweichung der Retentionen und eine endliche geometrische Summe.
Das liefert eine Bedingung für Gruppierung oder Rundung der
Koeffizienten. Die Schranke umfasst keine Kopplung im neuronalen
Graphen. `Token.Memory.InputSensitivity` baute erfolgreich.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/71bddc1/Token/Memory/InputSensitivity.lean)

Die Validierung wählte für die SwiGLU-Referenz bei 100 Mio.
Parametern die Spitzenlernrate 0,0003 aus vier Kandidaten.
Das gepaarte Training mit Seed 17 hat begonnen und auf beiden
Seiten die ersten Updates ausgeführt.
[XL-Versuchsprotokoll](https://github.com/SirGator/Nerva-Token/blob/fcd1aed/docs/benchmarks/scale-training.md#lernratenwahl-und-trainingsstart-bei-100-mio)

Der optionale Baby-1-Sensor kombiniert örtlichen Kontrast mit
einer lokal adaptierten Rezeptorspur. Zwei Offline-VM-Arme
erreichten Schritt 24 mit Wiederaufnahme bei Schritt 12.
Beide Bildjournale wurden mit identischen nativen Antworten
wiederholt. Damit ist der neue Zustandsweg in Sensory geprüft.
[Sensory-Protokoll](https://github.com/SirGator/NERVA_Modell/blob/850f110/research/baby1_workbench/LONG_RUN.md#lokale-rezeptive-adaption-bei-gleicher-motorregulation)

### Langsame Retention pro Neuron

Die kontinuierliche Runtime kann die gemeinsame langsame Retention
je Neuron über einen additiven Offset ändern. Die Zuordnung benutzt
stabile Neuronen-IDs. Bei aktiven Offsets müssen die gemeinsame und
die effektiven Retentionen im Intervall `[0, 1]` liegen. Replay
prüft, ob die Parameterzuordnung noch passt, und verwirft veraltete
Replay-Punkte. Die Stabilitätsanalyse legt die größte tatsächlich
verwendete Retention zugrunde.

Der kontinuierliche Zellübergang protokolliert die effektive
Retention. BPTT liefert sowohl die gemeinsame Ableitung als auch
die Beiträge je Neuron für gruppierte Optimierer. Finite Differenzen
prüfen zwei unterschiedliche Retentionen in einem Zyklus über zwei
Sequenzabschnitte. CPU-Batch-Lanes und CUDA-Übergänge unterstützen
dieselben Offsets. Kompakte CUDA-Graphen verwenden mit aktiven
Offsets die gewöhnliche Aggregation und den CUDA-Zellübergang.

Token speichert disjunkte Retentionsgruppen und deren gelernte
Offsets in Trainings- und Inferenzarchiven. Der Gruppengradient
summiert die Zeilenableitungen der zugeordneten Neuronen. Auf CPU
und CUDA stimmten die Gruppenupdates innerhalb der geprüften
numerischen Toleranz überein. Bei je einem normalen Replay-Update
ab Medium- und Large-Checkpoint blieben Modell- und Trainingsarchive
bytegleich zur vorherigen Version. Der neue Übergangsdatensatz
speichert einen zusätzlichen Retentionswert. Die 22 nativen
Baby-1-Regressionstests bestanden gegen den neuen Framework-Stand.

Beim synthetischen Delayed Recall mit 64 Fülltokens traf die
Variante mit vier Gruppen das erste Zieltoken in 22 von 45 Fällen.
Die Variante mit einer Gruppe traf es in 13 von 45 Fällen. Die
vollständige Viererfolge gelang in keiner der beiden Varianten.
Der gepaarte Medium-Vergleich auf Buchtext endete nach 65.536
zusätzlichen Zielübergängen je Arm. Die vier Gruppen lagen in
beiden Seeds innerhalb von 0,00002 Nats pro Token zur Einzelgruppe.
[P1-Messung und Reproduktion](https://github.com/SirGator/Nerva-Token/blob/f31483f/docs/architecture-research.md#kontrollierter-abruf-mit-retentionsgruppen)

### Selektive assoziative Schreibzugriffe

Der gemeinsame assoziative Speicher akzeptiert eine optionale
Schreibstärke für additive und normalisierte Delta-Updates. Bei
Schreibstärke null bleibt die Matrix erhalten. Volle Stärke
reproduziert das bisherige Update. Die Rückwärtsrechnung liefert
zusätzlich den Gradienten der Schreibstärke. Finite Differenzen
prüfen diesen Gradienten, ebenso die Ableitungen nach Retention,
Schlüssel, Wert, Abfrage und vorheriger Matrix.
[Framework-Implementierung](https://github.com/SirGator/NERVA/commit/335fbcd)

Lean beweist im idealen Delta-Modell die Update-Endpunkte, die
Skalierung orthogonaler Abfragen und eine Kontraktionsschranke
unter gemeinsamen Schreibdaten und gemeinsamer Schreibstärke.
[Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/f79a761)

NERVA Token trainiert die Schreibstärke kausal aus der Ausgabe
des Backbones. Ein Integrations- und Archivtest prüft denselben
Verlust für native, deklarative und geladene Inferenz sowie
das Zurücksetzen des temporären Zustands. Beim verzögerten
Abruf mit 64 und 256 Fülltokens schrieb das gelernte Gate die
Nutzlast stärker als Fülltokens. Über drei Seeds und drei
Schreibvarianten gab es keinen vollständigen freien Abruf.
[Token-Versuch, Medium-Ergebnisse und Reproduktion](https://github.com/SirGator/Nerva-Token/blob/5d1cb40/docs/architecture-research.md#selektives-schreiben-in-den-assoziativen-speicher)

Die 22 nativen Baby-1-Regressionstests bestanden gegen den
Framework-Stand mit assoziativer Schreibsteuerung.

### Konvergenzbasierte Rechentiefe auf Medium-Buchtext

Zwei eingefrorene Medium-Exporte mit harter Grenze von zwei
Schritten wurden auf Buchtext mit konstant einem Schritt,
konstant zwei Schritten und einer Konvergenzregel verglichen.
Die Validierung legte maximal 0,01 Nats zusätzlichen Verlust
pro Token und mindestens zwei Prozent Auslastung je Tiefe fest.
Die Konvergenzregel sparte bei Toleranz 1,35 rund 12 bis 13
Prozent der gemessenen Schritte. Dabei stieg der Verlust je nach
Seed um 0,91 bis 1,04 Nats pro Token. Innerhalb des Verlustbudgets
lag die Schrittzahl fast durchgehend bei zwei. Beide Testbücher
wurden für die festen Kontrollen ausgewertet.
[Token-Benchmark auf Buchtext](https://github.com/SirGator/Nerva-Token/blob/49b28b6/docs/benchmarks/declarative-halting.md#konvergenzbasierte-tiefe-auf-buchtext)

### Trainierbare Adressen für den gemeinsamen Delta-Speicher

Lineare Projektionen und ihre Ableitungen werden von der bestehenden
assoziativen Ereigniskomposition und von Token gemeinsam verwendet.
Token kann die Projektion für Schreibschlüssel und Abfrage teilen
oder getrennt trainieren. Training und Inferenz speichern die
persistent trainierten Projektionen im deklarativen Archiv.

Der getrennte Arm reagierte bei 64 zusätzlichen Fülltokens stärker
auf ausgetauschte Schreibwerte. Beide Schreibvarianten wurden in
52 von 192 Fällen korrekt abgerufen, gegenüber 54 von 192 mit
geteilten trainierten Adressen. Die geteilte Projektion war bei
Paaren mit verschiedenen Abfragen häufiger in beiden Fällen korrekt.
Lean formalisiert den Einfluss der Überlappung zwischen Schlüssel
und Abfrage sowie den exakt orthogonalen Schreibsuffix.
[Ablation und Reproduktion](https://github.com/SirGator/Nerva-Token/blob/d76bdc1/docs/architecture-research.md#trainierbare-adressen-f%C3%BCr-schl%C3%BCssel-und-abfragen) · [Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/31efbe6)

### Ressourcenplanung bis zu einer Milliarde Parameter

Die Roadmap führt Architekturentwicklung, Skalierung und
Rechenoptimierung parallel. Sie setzt Freigaben für wachsende
Trainingsbudgets von 5 Mio. bis zur Milliardenstufe. Bei einer
Milliarde Parametern überschreiten die vier FP32-AdamW-Arrays
mit 16 GB bereits die lokale GPU-Kapazität von 12 GiB.

Die Ressourcenprüfung berechnet die Parameter-Nutzlast, die
Trainingszeit für beobachtete und angenommene Durchsätze sowie
die dichten Gate- und Signalfelder für ganze Tapes und Replay.
Für die XL-Konfiguration ergeben sich für diese beiden Felder
9,49 GB bei zwei vollen 256-Token-Tapes und 0,22 GB bei einem
gleichzeitig rekonstruierten 12-Token-Segment. Die gesamte
Spitzenbelegung wird separat gemessen.
[Skalierungsplan und Rechner](https://github.com/SirGator/Nerva-Token/blob/70d62b7/docs/scaling-roadmap.md) · [Formalisierte Ressourcenbudgets](https://github.com/SirGator/NERVA_Math/commit/3ce4ee3)

### Lesezugriffe zwischen assoziativen Schreibereignissen

Die Token-Schreibmaske verwendet den vorhandenen reinen Lesezugriff
des gemeinsamen assoziativen Speichers. Bei maskierten Tokens
bleibt die Matrix unverändert und der Backbone läuft weiter.
Unabhängige Abfragen vermeiden die Projektion des Schreibschlüssels
an diesen Positionen. Numerische Gradientenprüfungen decken die
kombinierten Lese- und Schreibgradienten bei gemeinsamen und
getrennten Adressen ab.

Mit unterdrückten Füllwrites bei Training und Auswertung blieb die
Reaktion auf die alte Nutzlast bei 64 und 256 Fülltokens gleich.
Bei getrennter Adressierung betrug die Tauschdifferenz im mittleren
Ersttokenverlust rund 0,1505 Nats. Die vollständige Viererfolge
gelang in keiner Variante. Das Ergebnis grenzt den Beitrag der
Schreibinterferenz gegenüber dem gezielten Lesen der Reihenfolge ein.
[Ablation und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/cfd4920/docs/architecture-research.md#vollst%C3%A4ndig-unterdr%C3%BCckte-schreibzugriffe-bei-f%C3%BClltokens)

### Ausgabegradienten im Segment-Replay

Token speichert Ausgabegradienten zusammen mit den normalisierten
Merkmalen des ersten Vorwärtsdurchgangs. Bitgleiche Replay-Merkmale
erlauben die Wiederverwendung des Gradienten. Die lineare
Rückwärtsprojektion und das rekurrente BPTT laufen wie bisher.
Der zusätzliche Hostspeicher für diese Daten ist auf 32 MiB je
Sequenz begrenzt. Bei abweichenden Merkmalen oder vollem Cache
berechnet der bisherige Pfad die Vorhersage erneut.

Je ein instrumentierter Medium- und Large-Lauf sparte 512
Vorhersageprojektionen im Replay. Je zwei CUDA-Paarungen pro Modell
lieferten bytegleiche Modell- und Trainingsarchive. Die Laufzeit
streute bei paralleler GPU-Last. Die Messung bestätigt die
eingesparten Operationen für die geprüften Checkpoints.
[Benchmark, Rohdaten und Reproduktion](https://github.com/SirGator/Nerva-Token/blob/ca8d891/docs/benchmarks/scale-training.md#wiederverwendete-ausgabegradienten-beim-segment-replay)

### Geordnete Abfragen im assoziativen Speicher

Der gemeinsame Adresscursor verwendet aufsteigende, begrenzte
Schreibkoordinaten. Beim Start des Abrufs schließt er die Schreibphase.
Feste und fortlaufende Abfragen verbrauchen jeweils höchstens so
viele Schritte wie belegte Plätze. Token verbindet den Cursor mit
der vorhandenen Delta-Matrix. Ein sichtbarer Abrufmarker startet
die erste Abfrage, und die weiteren Ausgaben rücken den Cursor vor.
Im Training fließt der Gradient zu den gespeicherten Wertmerkmalen.

Bei 1.024 Fülltokens kopierte die fortlaufende Abfrage 31 von 45
Viererfolgen exakt. Feste und fortlaufende Abfrage trafen das erste
Token in 45 von 45 Fällen. Die drei Kontrollen erzielten null
vollständige Kopien. Das Ergebnis gilt für den markierten Abruf
mit bekannten Schreibrollen. Der Lean-Beweis zeigt bei Retention
eins und einmal beschriebenen Einheitskoordinaten den Abruf mit
halber Amplitude sowie die Unabhängigkeit der Speicherplätze.
[Versuch und Reproduktion](https://github.com/SirGator/Nerva-Token/blob/ef74c72/docs/architecture-research.md#geordneter-abruf-aus-assoziativen-speicherpl%C3%A4tzen) · [Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/afda02a)

### CUDA-Rückwärtsprojektion in Gruppen

Das CUDA-Backend trennt die Zahl der gleichzeitig projizierbaren
Zeilen von der Zahl der Gewichtsgradientenpuffer. Token hält beim
seriellen Replay einen Puffer und projiziert Eingabegradienten
segmentweise in Gruppen mit höchstens 32 Zeilen. Die Tests prüfen
sowohl einen größeren Projektionsbatch mit nur einem Pufferslot als
auch eine Token-Sequenz mit mehr als einer Gruppe pro Segment.

Bei je 512 Zielen sank die gemessene Zahl der entsprechenden
CUDA-Starts auf Medium und Large von 512 auf 44. Die vier A/B-Paare
erzeugten bytegleiche Modell- und Trainingsarchive. Die Laufzeit
streute auf der parallel genutzten GPU. Alle 22 nativen
Baby-1-Regressionstests bestanden gegen diesen Framework-Stand.
[CUDA-Benchmark und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/e0b1e66/docs/benchmarks/scale-training.md#geb%C3%BCndelte-cuda-r%C3%BCckw%C3%A4rtsprojektion-im-segment-replay)

### Variable Abruflänge und gelerntes Endtoken

Eine begrenzte Greedy-Sitzung kann am gelernten Endtoken stoppen.
Der Versuch trainierte Nutzlasten mit vier und sechs Symbolen.
Trainings-, Validierungs- und Testgruppen blieben anhand der ersten
drei Symbole getrennt. Bei sieben ungesehenen Nutzlasttokens und
1.024 Fülltokens kopierte der geordnete Speicher bei vorgegebener
Länge 19 von 72 Folgen exakt. Mit selbst gewähltem Endtoken gelang
dies bei 6 von 72 Folgen. Backbone und fester Speicherabruf kamen
in beiden Messungen auf null. Die drei Seeds wurden je Arm mit
demselben Zieltokenbudget trainiert. Abrufmarker und Schreibmaske
waren in dieser Aufgabe vorgegeben.
[Versuch und Rohdaten](https://github.com/SirGator/Nerva-Token/blob/e4548ed/docs/architecture-research.md#variable-abrufl%C3%A4nge-und-gelerntes-endtoken)

### Optionaler CUDA-Batch für den Vorwärtsdurchlauf

Der gemeinsame CUDA-Kernel sammelt mehrere Gewichtsgradienten in
einem Puffer in unveränderter Reihenfolge. Token bündelt damit
optional den Ausgabekopf beim ersten Vorwärtsdurchlauf im
Segment-Replay. Bei Medium bestätigt die Instrumentierung je
44 statt 512 Starts für Vorhersage und Gewichtsgradienten.
Zwei XL-Paarungen erreichten im Median 26,070 statt
28,504 Sekunden pro Update. Large war mit der Bündelung in
beiden Paaren langsamer. Die sechs Paarungen lieferten jeweils
bytegleiche Archive. Der Laufzeittest fand auf einer parallel
genutzten GPU statt. Alle 22 nativen Baby-1-Regressionen
bestanden gegen den Framework-Stand mit dem neuen Kernel.
[Vergleich und Reproduktion](https://github.com/SirGator/Nerva-Token/blob/e895b16/docs/benchmarks/scale-training.md#geb%C3%BCndelter-cuda-ausgabekopf-beim-ersten-replay-durchlauf)

### Mehrere Schlüssel speichern, überschreiben und abrufen

Die kombinierte Token-Aufgabe fragt drei Schlüssel nach einem
Überschreibvorgang und bis zu 1.024 Fülltokens ab. Ein Gegenpräfix
ändert die früheren Werte bei gleicher Abfrage und Füllstrecke.
Mit gelernten Adressen gelangen 112 von 432 Fällen vollständig.
Mit expliziten Adressen waren es 317 von 432. Beide Token-Adapter
verwenden den gemeinsamen Delta-Speicher. Explizite Adressen trafen
alle unveränderten Werte. Bei 115 von 432 Überschreibungen gab das
Modell weiterhin den alten Wert aus.

Lean zeigt für einen Einheitsvektor bei Retention eins das
verbleibende Viertel des früheren Merkmals nach einem zweiten
Schreibvorgang. Fremde orthogonale Koordinaten bleiben erhalten.
Der Rust-Test prüft die Gradienten durch den Überschreibvorgang
auch numerisch. Die Übertragung auf gelernte Adressen und Texte
bleibt Gegenstand des nächsten Versuchs.
[Aufgabe und Messwerte](https://github.com/SirGator/Nerva-Token/blob/c84a076/docs/architecture-research.md#mehrere-schl%C3%BCssel-mit-verz%C3%B6gerter-%C3%BCberschreibung) · [Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/c2b88e7)

In einer fortgesetzten Sitzung mit drei Abfragen ohne erneute
Eingabe des Schreibpräfixes gelangen bei expliziten Adressen
295 von 432 Fällen vollständig. Geordnete Adressen erreichten
15 und gelernte Adressen null vollständige Fälle. Im Training
wurde jeweils eine einzelne Abfrage beaufsichtigt.
[Probe mit fortgesetztem Zustand](https://github.com/SirGator/Nerva-Token/blob/67b1b9e/docs/architecture-research.md#drei-abfragen-in-einer-fortgesetzten-sitzung)

### Baby-1-Diagnose nach einer Änderung der Umgebung

Im selben Debian-Gast wechseln die zwölf Felder ihre Position.
Der Gast behält ihre Inhalte, und das Modell behält seinen
neuronalen Zustand. In drei Seeds erreichte die Motorregulation
34 sichtbare Aufrufe nach der Verschiebung. Quorumfenster und
Zufall erreichten 11 beziehungsweise 30. Die Zahl der erneut
verwendeten Funktionen sank bei Motorregulation von sieben auf
zwei gegenüber der festen Anordnung. Alle 972 Entscheidungen
der verschobenen Läufe wurden aus den Bilddaten exakt wiederholt.
[Versuch und Kontrollen](https://github.com/SirGator/NERVA_Modell/blob/5a728c3/research/baby1_workbench/README.md#funktionsfelder-an-neuen-positionen)

### Geräteauswahl und lokale Quellen im regulären Debian-Gast

Die erste freie Desktop-Sitzung wurde am gemeinsamen Gast- und
Modellcheckpoint fortgesetzt. Alle 24 weiteren Motorentscheidungen
waren im nativen Replay gleich. Eine getrennte Maus- und
Tastaturauslese hebt die geräteübergreifende Konkurrenz auf, ohne
die Zählung oder den zeitlichen Vergleich innerhalb eines Geräts
zu ändern. Bei pixelgleichem Start ergaben sich in 64 Fenstern 24
tatsächliche Zeigerpositionsänderungen mit lokaler Plastizität und
12 im eingefrorenen Arm. Mit gemeinsamer Auslese waren es null.
Die Öffnung des Aufgabenblatts und der Abschluss des Auftrags
blieben in dieser Kurzprobe offen.
[Physische Motorprüfung](https://github.com/SirGator/NERVA_Modell/blob/b769db1/research/observatory/DESKTOP_MOTOR.md) · [Lean-Auswahlregel](https://github.com/SirGator/NERVA_Math/commit/de6db9a)

Der reguläre Sensory-Gast kann lokale Quellen als
schreibgeschütztes Medium bereitstellen. Die physische
Operatorprobe öffnete das Medium in Thunar und bestätigte
sichtbare Inhalte in LibreOffice Writer und Firefox. Der
Beobachtungslauf verifiziert den Nur-Lese-Status und bindet
die Quellenprüfsumme an die gemeinsame Fortsetzung von
Gast und Modell.
[Quellenprofil und Ergebnis](https://github.com/SirGator/NERVA_Modell/blob/fa569b5/research/SENSORY_DESKTOP_RESEARCH.md#maus-tastatur-und-lokale-quellen)

In einer freien Sitzung mit Quellenmedium öffneten die
Modellhandlungen Thunar und Firefox. In 512 Fenstern gab es
51 Zeigerpositionsänderungen. Weitere 159 Befehle nach unten
trafen bereits den Bildschirmrand. Die Nutzung des angebotenen
Quellentextes ist offen. Der nächste Motorvergleich kann an
dieser gemessenen Randblockade ansetzen.
[Freier Lauf mit Quellenmedium](https://github.com/SirGator/NERVA_Modell/blob/7df5689/research/SENSORY_DESKTOP_RESEARCH.md#freie-erkundung-mit-lokaler-bibliothek)

### Frühe Entwicklungsphasen im regulären Desktop

Die Auswertung erfasst neue und wiederkehrende Handlungsmuster,
ihre Verteilung sowie Orts- und Bildänderungen über Zeitabschnitte.
Die einstündige Erkundung setzt denselben Debian-Gast und denselben
neuronalen Zustand aus dem Bibliothekslauf fort. Sie sichert alle
zehn Minuten Modellzeit einen gemeinsamen Zustand.

Zwei feste Archivbilder lösten in der Gegenprobe verschiedene
Ausgaben aus, auch bei eingefrorener Plastizität. Nach derselben
Vorgeschichte unterschieden sich die lokalen Lern- und Gefrierarme.
Die Zuordnung einer Handlung zu einer bestimmten Wirkung und der
Gedächtniserhalt über längere Zeit bleiben offen.
[Entwicklungsphasen und Gegenprobe](https://github.com/SirGator/NERVA_Modell/blob/0969c2e/research/SENSORY_DESKTOP_RESEARCH.md#gegenprobe-zur-fr%C3%BChen-wahrnehmung)

Die Verschiebung der Aktionskopien bei denselben Desktopbildern
änderte die spätere Mausausgabe auch bei eingefrorener Plastizität.
Der Effekt blieb in zwei Aufnahmen bis zum Ende der identischen
Folge sichtbar. Die gemeinsame Folgedauer lag bei 6,4 und 19,2
Sekunden Modellzeit. Ein Phasenübergang zur gelernten
Handlung-Wirkungs-Zuordnung erfordert daher einen Nachweis
über diesen Unterschied hinaus.
[Gepaarte Zeitkontrollen](https://github.com/SirGator/NERVA_Modell/blob/4370efe/research/SENSORY_DESKTOP_RESEARCH.md#zeitliche-zuordnung-von-aktionskopien)

Die lokale Rückmeldung an einen am Rand blockierten Motorkanal
verbesserte in einem Seed die tatsächlichen Ortsänderungen und
verschlechterte sie im anderen. Sie bleibt optional. Ein unabhängiger
nativer Replay-Lauf reproduzierte alle 192 Entscheidungen eines
Arms und den Modellcheckpoint bytegenau über einen Neustart.
[Randversuch und Geräteereignisse](https://github.com/SirGator/NERVA_Modell/blob/a7784dc/research/observatory/DESKTOP_MOTOR.md#lokale-r%C3%BCckmeldung-am-bildschirmrand)

### Baby-1 vor und nach dem ersten Layoutwechsel

Die fortlaufende Diagnose erfasste in zehn Modellminuten
4.137 sichtbare Aufrufe und acht erstmals verwendete Funktionen.
Der erste Layoutwechsel lag unmittelbar vor dem Checkpoint.
Die passende Gefrierkontrolle behält Latenzregler,
Quorumfenster und lokale Motorrückmeldung bei. In der Kurzprobe
mit Seed 90601 riefen beide Arme nach der Verschiebung je vier
neue Funktionen auf. Der plastische Arm löste zusätzlich eine
zuvor verwendete Funktion erneut aus. Aussagen über eine
reproduzierbare Wiederverwendung benötigen weitere Zeitabschnitte
und Seeds. [Baby-1-Gefrierkontrolle und Laufplan](https://github.com/SirGator/NERVA_Modell/blob/bee268c/research/baby1_workbench/README.md#zehn-modellminuten-und-passende-gefrierkontrolle)

In der ersten vollen Minute nach der Feldverschiebung erreichte
nur `b` ein Motorquorum. Der Kanal wurde 2.500-mal ausgegeben.
In vier Gastproben vom selben Modellcheckpoint stellte die alte
Anordnung an beiden Zeigerpositionen alle sieben Quoren wieder
her. Bei verschobener Anordnung blieb `b` der einzige Kanal.
Für diesen Zustand liegt der nächste Engpass in der Entstehung
der Quoren. Lean zeigt, dass eine Zeitstrafe bei relativer
Auswahl ein einzelnes Quorum in der Auswahl belässt.
[Gastprobe und Checkpoint](https://github.com/SirGator/NERVA_Modell/blob/42be25f/research/baby1_workbench/README.md#erste-modellminute-nach-dem-layoutwechsel) · [Lean-Beweis](https://github.com/SirGator/NERVA_Math/commit/9892d15)

Die vorhandene Rezeptoradaption brachte im geschlossenen
Versuch vom selben Checkpoint an beiden Startpositionen
wieder mehrere Quoren und wirksame Bewegungen hervor.
Bei einer Startposition kamen 16 sichtbare Funktionsaufrufe
hinzu. Die Rezeptorspur war mit dem Bild vor der
Feldverschiebung initialisiert. Der dritte Arm mit Spur
aus dem bereits verschobenen Bild blieb in der Kurzprobe
bei `b`. Der dauerhafte Effekt und die Robustheit über
weitere Netzstarts bleiben Gegenstand der Laufversuche.
[Physische Rezeptorprobe](https://github.com/SirGator/NERVA_Modell/blob/c1b2bb1/research/baby1_workbench/README.md#rezeptorspur-im-geschlossenen-gast)

Vier Modellminuten später bestätigte ein weiterer Gastvergleich
den Effekt für einen anderen Checkpoint desselben Netzstarts.
Die Rezeptorspur erzeugte 90 Ortsänderungen in 128 Fenstern.
Im Kontrollarm veränderten Tastendrücke alle Folgeframes,
während der Zeiger stehen blieb. Beide Arme verzeichneten
null sichtbare Funktionsaufrufe.
[Späterer Checkpoint und Replays](https://github.com/SirGator/NERVA_Modell/blob/5d78255/research/baby1_workbench/README.md#wiederholung-an-einem-sp%C3%A4teren-modellzustand)

In einer Modellminute nach vorbereiteter Rezeptorinitialisierung
erzeugte Baby-1 1.339 Ortsänderungen und 320 sichtbare Aufrufe
in neun Funktionen. Die beiden Kontrollarme blieben bei
`b`. Im letzten Abschnitt konzentrierten sich die
Funktionsaufrufe auf `light`. Der Folgevergleich beginnt
vom selben Netzstart und erwirbt die Rezeptorspur
während des regulären Gastlaufs.
[Minutenvergleich und Replays](https://github.com/SirGator/NERVA_Modell/blob/13c3580/research/baby1_workbench/README.md#eine-modellminute-freie-handlungen-nach-der-wiederaufnahme)

Im Offline-Vergleich blieben nach einer kurzen Stimulation
mit umverteilten Rezeptoradressen bei aktiver Plastizität
Richtungsbefehle sichtbar. Die Impulszeiten, Anzahl,
Farbklasse und Polarität der Impulse waren in der Stimulation
gleich. In der anschließenden Phase waren sämtliche
Rezeptorimpulse gleich. Bei eingefrorenen Gewichten fehlten
Richtungsbefehle in dieser Folgephase.
[Budgetgleiche Kontrollen](https://github.com/SirGator/NERVA_Modell/blob/f56db0d/research/baby1_workbench/README.md#zeitlich-und-mengenm%C3%A4%C3%9Fig-gleiche-impulse-an-anderen-rezeptororten) · [Lean-Beweis zur Budgeterhaltung](https://github.com/SirGator/NERVA_Math/commit/baaa14c)

Die freie Debian-Erkundung wurde nach dem Verlust der
QEMU-Verbindung am letzten gemeinsamen Checkpoint
wiederaufgenommen. Der Sicherungsabstand beträgt jetzt
zwei Modellminuten.
[Wiederaufnahme der Debian-Erkundung](https://github.com/SirGator/NERVA_Modell/blob/b85d33a/research/SENSORY_DESKTOP_RESEARCH.md#fortlaufende-freie-erkundung)

Der Fortsetzungstreiber kann den ursprünglichen Zeitplan nach
einer Unterbrechung weiterführen. Er bestätigt die vorhandenen
Checkpoints und archiviert unvollständige Versuche. Eine
getrennte Offline-Rekonstruktion stellt einen Modellzustand
aus einem verifizierten Teiljournal wieder her und prüft
Motorausgaben, Spikezählungen der Motorkanäle und Modelluhr.
[Fortsetzungs- und Rekonstruktionsbefehle](https://github.com/SirGator/NERVA_Modell/blob/6ac11b1/research/observatory/README.md#reproduktion)

### Geräteauswahl und frühe Exploration auf Debian

Im ersten vollständig gesicherten Fortsetzungsblock
bestätigte das Geräte-Audit 418 Ortsänderungen, 542
blockierte Bewegungen und 420 Klicks. Die kumulierte
Modellzeit beträgt 145,6 Sekunden. Die Intervallauswertung
zeigt nach anfänglich vielen neuen Mustern längere Folgen
von Positionswechseln im Zweierzyklus. Der gemeinsame
Checkpoint trägt den weiteren Stundenlauf. [Intervallauswertung und Fortsetzung](https://github.com/SirGator/NERVA_Modell/blob/88503ad/research/SENSORY_DESKTOP_RESEARCH.md#fortlaufende-freie-erkundung)

Im rekonstruierten Randabschnitt feuerten erreichbare
Richtungskanäle bereits in allen 128 Fenstern. Sie
verloren die gemeinsame Mausauswahl. Der Geräteadapter
bietet nun eine eigene Richtungsgruppe mit lokalen
Nutzungs- und Randabzügen. In zwei physischen Kurzproben
stiegen die wirksamen Bewegungen von 30 auf 126 und
von 36 auf 120 je 128 Fenster. Ein Fenster kann jetzt
sowohl einen Richtungsbefehl als auch ein Klick- oder
Radereignis ausführen. In beiden Seeds wurden weiterhin
Zweierzyklen beobachtet. Die Nutzung im längeren Lauf
und Veränderungen durch lokale Plastizität sind offen.
[Gastvergleich und Reproduktionsdaten](https://github.com/SirGator/NERVA_Modell/blob/88503ad/research/observatory/DESKTOP_MOTOR.md#geschlossener-gastvergleich)

Lean begrenzt den Einfluss des lokalen Abzugs auf die
Rangfolge bei mindestens zwei Spikes Vorsprung. Der
native Replay reproduzierte in allen vier Armen die
gesamte Beobachtungsreihe und den finalen CPU-Checkpoint
über einen Neustart. [Formale Ausleseschranke](https://github.com/SirGator/NERVA_Math/commit/beb5429)

Der Beobachter kann wiederkehrende sichtbare Dialoge anhand
eines verifizierten Bildausschnitts und der protokollierten
Geräteaktionen erfassen. Im fortlaufenden Debian-Lauf erschien
der Firefox-Dialog zur Tastaturnavigation zwölfmal innerhalb
von zwei Fenstern nach einer F7-Ausgabe. Ein weiterer Pixeltreffer
entstand durch das Ende einer Verdeckung. Das liefert eine
messbare Umweltreaktion für die frühen Entwicklungsphasen.
Ob das Modell die Wirkung gelernt hat, bleibt anhand von
Vergleichsverläufen zu prüfen. [Dialogereignisse und Prüfkommando](https://github.com/SirGator/NERVA_Modell/blob/04c3b97/research/SENSORY_DESKTOP_RESEARCH.md#wiederkehrender-firefox-dialog)

Der Geräte-Audit kann jetzt auch einen begrenzten Teil eines
laufenden Abschnitts prüfen. Nach einer F7-Ausgabe öffnete
Firefox den Dialog und dunkelte den Hintergrund ab. Die
aktive Ausgabe sank von 64 auf 18 Fenster je Abschnitt mit
64 Fenstern und erreichte nach einer eigenen
Escape-Ausgabe und der sichtbaren Rückkehr des hellen
Hintergrunds wieder 64. Der laufende Versuch lieferte damit
eine messbare Abfolge aus eigener Handlung, Änderung der
Umgebung und geänderter Motoraktivität. Die Ursache des
Ausgabeeinbruchs wird im Replay isoliert.
[Geprüfter Teilausschnitt](https://github.com/SirGator/NERVA_Modell/blob/5eb91ca/research/SENSORY_DESKTOP_RESEARCH.md#weniger-motoraktivit%C3%A4t-w%C3%A4hrend-eines-dialogs)

Mit der getrennten Richtungswahl blieb die Bewegung in einem
ersten Netzstart über eine gesamte Modellminute verfügbar.
Von 1.200 Richtungsbefehlen führten 1.185 zu tatsächlicher
Zeigerbewegung. Die Aufnahme enthält Thunar und mehrere
Dialoge. Die Gefrierkontrolle übernimmt denselben
Motorregler und dasselbe Startbild. [Minutenmessung und Prüfsummen](https://github.com/SirGator/NERVA_Modell/blob/d4842e1/research/observatory/DESKTOP_MOTOR.md#eine-modellminute-freie-exploration)

Vier Replays vom selben Zustand vor dem dunklen
Firefox-Dialog hielten die Aktionskopien fest. Das
aufgezeichnete Bild führte zu 36 aktiven Fenstern von
128. Bei erhaltener Dialogzone und aufgehelltem
Hintergrund waren es 127. Auch das Bild vor der
Dialogöffnung erzeugte bei halbierter Helligkeit nur
23 aktive Fenster. Damit ist die Helligkeitsabhängigkeit
in diesem Zustand unabhängig vom sichtbaren Dialog
messbar. Die geschlossene Ausführung und die Robustheit
über weitere Netzstarts bleiben die nächsten Prüfungen.
[Rekonstruktion und Gegenproben](https://github.com/SirGator/NERVA_Modell/blob/b3f21e6/research/SENSORY_DESKTOP_RESEARCH.md#gegenprobe-zur-abdunkelung)

Vier Bildpaare vor und nach selbst ausgelösten
Firefox-Dialogen änderten die Motorausgabe nach
plastischer wie nach eingefrorener Vorgeschichte.
Nach dem Unterbrechen der Sehsynapsen verschwanden
die paarweisen Unterschiede. Die gezielte Zuordnung
der F7-Aktion zur Wirkung bleibt anhand
helligkeitsgleicher Bilder und neuer Szenen zu prüfen.
[Neuronale Replay-Gegenprobe](https://github.com/SirGator/NERVA_Modell/blob/3918558/research/SENSORY_DESKTOP_RESEARCH.md#neuronale-reaktion-auf-die-sichtbare-%C3%A4nderung)

Der visuelle Helligkeitsencoder besitzt eine optionale
Verstärkung pro Rezeptorfeld. Im Replay mit unveränderten
Debian-Bildern und Aktionskopien stieg die Motoraktivität
von 36 auf 125 von 128 Fenstern. Der native Checkpoint
erhält die Referenzen über einen Neustart. Lean beweist,
dass die Verstärkung die festgelegte Obergrenze für die
Rezeptorrate einhält und bei starker Abdunkelung nur
einen begrenzten Ausgleich ermöglicht. Im Modell ist die
Anpassung für neue visuelle Sitzungen und Offline-Forks
verfügbar. Der physische Regelkreis bleibt Gegenstand des
Gastvergleichs. [Implementierung und Replay](https://github.com/SirGator/NERVA_Modell/blob/0f0a7fc/research/SENSORY_DESKTOP_RESEARCH.md#lokale-helligkeitsanpassung-im-wahrnehmungspfad) · [Lean-Beweise](https://github.com/SirGator/NERVA_Math/commit/a24ae8f)

Mit der bisherigen getrennten Richtungswahl blieben bei
Seed 54 sowohl der plastische als auch der eingefrorene
Arm eine Modellminute lang aktiv. Die Paare erreichten
1.185 und 1.067 wirksame Bewegungen. Seed 55 wird nach
Wiederaufnahme desselben Testgasts separat geprüft.
[Minutenvergleich](https://github.com/SirGator/NERVA_Modell/blob/0f0a7fc/research/observatory/DESKTOP_MOTOR.md#eine-modellminute-freie-exploration)

Der Stundenlauf hat den gemeinsamen Zustand nach 265,6
Modellsekunden gesichert und den nächsten Block begonnen.
Die letzten 1.085 geprüften Fenster des zweiten Blocks
blieben nach dem Wechsel zum dunkleren Desktop ohne
Motorausgabe. Dieser zweite Fall prüft die Anpassung
bei einem Szenenwechsel statt einer Abdunkelung
innerhalb desselben Firefox-Fensters. [Geprüfter Langzeitcheckpoint](https://github.com/SirGator/NERVA_Modell/blob/0f21d05/research/SENSORY_DESKTOP_RESEARCH.md#zweiter-gemeinsamer-fortsetzungscheckpoint)

Im zweiten Replay erhöhte die Anpassung die aktiven
Fenster von 14 auf 61 während des Übergangs zu Xfce.
Auf dem anschließend vollständig sichtbaren dunklen
Desktop erzeugten beide Varianten keine Richtungsbefehle.
Im nächsten Live-Abschnitt fiel das Kamerabild im
Leerlauf vollständig auf RGB null. Ein separates
reguläres Debian-Profil soll die Anzeige für die
nächsten Langläufe aktiv halten. Es wird über die
bekannte Leerlaufgrenze geprüft. [Zweite Gegenprobe](https://github.com/SirGator/NERVA_Modell/blob/9829c91/research/SENSORY_DESKTOP_RESEARCH.md#wechsel-zur%C3%BCck-zum-dunklen-desktop) · [Gastprofil](https://github.com/SirGator/NERVA_Modell/blob/9829c91/research/observatory/README.md#reproduktion)

Das Anzeigeprofil lieferte in der separaten Leerlaufprobe nach
640 Hostsekunden ohne Eingaben weiterhin ein sichtbares Bild.
Ein neuer Gast mit demselben lokalen Quellenmedium übernahm
den neuronalen Zustand von Fenster 5.312. Vor der ersten
Beobachtung blieben die bisherigen 2.990.963 Nutzdatenbytes
des Modells erhalten. Die Helligkeitsanpassung fügte 65 Bytes
hinzu. Der Geräte-Audit bestätigte in der neuen Umgebung
230 aktive Fenster, 30 Ortsänderungen und drei Klicks.
Der unabhängig neu gestartete Replay bestätigte den
Endzustand bytegenau. Der Stundenlauf setzt vom gemeinsamen
Checkpoint bei Fenster 5.568 aus fort.
[Leerlaufprobe, Transfer und Replay](https://github.com/SirGator/NERVA_Modell/blob/5fded5e/research/SENSORY_DESKTOP_RESEARCH.md#freie-erkundung-nach-dem-gastwechsel)

Der Minutenvergleich mit getrennter Richtungswahl ist für
beide Netzstarts vollständig. Je 1.200 Fenster ergaben auch
für Seed 55 mehr wirksame Bewegungen in der plastischen
Variante. Sie erreichte 1.166 gegenüber 1.082 in der
Gefrierbedingung. Die Gegenprobe schaltet Gewichtslernen,
Strukturentwicklung und Homöostase gemeinsam ab.
[Gepaarte Minutenmessung](https://github.com/SirGator/NERVA_Modell/blob/8f8ec7f/research/observatory/DESKTOP_MOTOR.md#gepaarter-minutenvergleich-der-lernregime)

Der physische Kurzvergleich der Helligkeitsanpassung ergab bei
Seed 54 mehr wirksame Bewegungen von 226 auf 250 und bei Seed 55
weniger von 222 auf 185 je 256 Fenster. Beide Gastpaare begannen
mit pixelgleichem Startbild. Der Bewegungseffekt hing
im freien Gastlauf vom Netzstart ab.
[Physischer Vergleich](https://github.com/SirGator/NERVA_Modell/blob/91d1561/research/observatory/DESKTOP_MOTOR.md#helligkeitsanpassung-in-freier-erkundung)

Der alte Kontrollgast ist bis 385,6 Modellsekunden gemeinsam
gesichert. Im weiterlaufenden Gast zeigte der vom Modell
geöffnete Bildschirmfoto-Speicherdialog einen neuen
PNG-Eintrag. Der sichtbare Dateieffekt gehört zur frühen
Explorationsmessung. [Kontrollblock und sichtbare Wirkung](https://github.com/SirGator/NERVA_Modell/blob/91d1561/research/SENSORY_DESKTOP_RESEARCH.md#freie-erkundung-nach-dem-gastwechsel)

Im ersten weiteren Abschnitt mit dem sichtbaren Gastprofil
startete das Modell Firefox. Vor dem XFCE-Abmeldedialog
wurden 121 verschiedene Handlungsmuster erfasst. Nach der
letzten Ausgabe im ersten Dialogfenster folgten im geprüften
Ausschnitt 309 Fenster ohne Geräteaktion. Die Kernaktivität
blieb weitgehend erhalten, während die Motorspikes einbrachen.
Der Geräte-Audit bestätigte alle 896 geprüften Fenster.
[Beobachtung und Rekonstruktionsbefehl](https://github.com/SirGator/NERVA_Modell/blob/2f9d018/research/SENSORY_DESKTOP_RESEARCH.md#firefox-start-und-aktivit%C3%A4tseinbruch-im-fortgesetzten-gast)

Die Gegenprobe im wiederhergestellten Zustand reproduzierte
alle 128 Originalfenster. Eine Aufhellung der Dialogfolge auf
den mittleren RGB-Wert des vorherigen Bildes erhöhte die Zahl
aktiver Fenster von einem auf 18. Das unveränderte vorherige
Bild ergab 31, seine abgedunkelte Version drei. Diese Replay-
Ergebnisse zeigen einen teilweisen Helligkeitseffekt bei
weiterhin schwacher Motoraktivität in der Dialogszene.
[Bildvarianten und Ergebnisse](https://github.com/SirGator/NERVA_Modell/blob/5c839d7/research/SENSORY_DESKTOP_RESEARCH.md#helligkeitsgegenprobe-am-abmeldedialog)

In zwei Checkpoints des fortgesetzten Gasts lagen alle 105
erregenden Motorkontakte unter ihrem Anfangsgewicht. Die
Summe lag bereits vor dem Abmeldedialog bei rund 24 Prozent
des Anfangswerts. Das Wiederherstellen ausschließlich
dieser Gewichte reaktivierte die eingefrorenen Kopien in
vier Desktop-Szenen und führte zugleich zu hoher
Motoraktivität über viele Kanäle. Der physische Folgeversuch
prüft die vorhandene lokale STDP-Ratenkorrektur ab Netzstart
in zwei gepaarten Modellminuten.
[Motorprojektion und Versuchsaufbau](https://github.com/SirGator/NERVA_Modell/blob/2add731/research/SENSORY_DESKTOP_RESEARCH.md#motorprojektion-in-zwei-gesicherten-zust%C3%A4nden)

Der wiederhergestellte Bibliotheksgast hat den ersten
vollständigen Block bis 398,4 Modellsekunden gesichert und
den nächsten Block geladen. Alle 2.400 Fenster bestanden
den Geräte-Audit. Nach dem Abmeldedialog traten nur zwei
weitere Tastenbefehle auf. Eine dosierte Erhöhung der
Motorgewichte brachte in Kopien wieder Ausgaben bei
deutlich weniger Motorspikes als die volle Wiederherstellung.
Im späten Abmeldedialog blieb der Richtungsbefehl aus.
[Vollständiger Block und dosierte Eingriffe](https://github.com/SirGator/NERVA_Modell/blob/b2002ed/research/SENSORY_DESKTOP_RESEARCH.md#vollst%C3%A4ndiger-120-sekunden-block-und-dosierte-motorprobe)

Lean prüft die Gewichtsgrenzen der dosierten Erhöhung
und die lineare Interpolation der erregenden Eingabe bei
festgehaltenen Ankünften. Für eine einzelne Schwellenprüfung
mit zwei Zellen gibt der Beweis das Intervall an, in dem
nur die gewünschte Zelle die Schwelle erreicht. Im
rekurrenten Gastlauf können sich die Ankünfte nach einer
Ausgabe ändern.
[Formale Schranken](https://github.com/SirGator/NERVA_Math/commit/a2089e5)

In der gepaarten physischen Minute mit Seed 54 erhielt
die lokale Ratenkorrektur die motorische Gewichtssumme
bei 130,93 gegenüber 90,54 im Kontrollarm. Die Zahl
verschiedener Handlungsmuster sank von 547 auf 341 und
Abwärtsrollen wurde häufiger. Damit sind der Erhalt der
Projektion und die Vielfalt der Erkundung getrennte
Erfolgskriterien.
[Physische Minutenmessung](https://github.com/SirGator/NERVA_Modell/blob/63c9a09/research/SENSORY_DESKTOP_RESEARCH.md#erste-physische-modellminute-mit-lokaler-ratenkorrektur)

Seed 55 replizierte den Erhalt der Motorgewichte und den
Rückgang der Handlungsvielfalt. Bei gleichbleibender
Richtungsauswahl variiert die neue optionale lokale
Nutzungshemmung nun auch die Konkurrenz unter Klicks
und Radaktionen. Im ersten physischen Ausschnitt mit
Seed 54 nahmen die Handlungsvielfalt und die Klickzahl
zu. Wirksame Zeigerbewegungen wurden seltener.
[Physischer Ausschnitt und Replay](https://github.com/SirGator/NERVA_Modell/blob/2a73af3/research/observatory/DESKTOP_MOTOR.md#lokale-nutzungshemmung-f%C3%BCr-klicks-und-radaktionen)

Das gemeinsame Pair-STDP kann motorische Afferenzen
mit getrennten LTP- und LTD-Faktoren zwischen null und eins
skalieren. Die Faktoren greifen bei der Gewichtsänderung.
Die zelluläre Homöostase behält ihre eigene Regel. Der
erste Versuch halbiert motorische LTD. In 320
gepaarten Replay-Fenstern erhielten beide Netzstarts
mehr Motorgewicht und erzeugten mehr Klickvorschläge.
Die Zahl verschiedener Handlungsmuster entwickelte sich
in den beiden Seeds unterschiedlich. Dynamisch gelernte
Faktoren über mehrere Ebenen wurden anschließend im
motorischen Modell erprobt.
[Replay und Versuchseinstellung](https://github.com/SirGator/NERVA_Modell/blob/2a73af3/research/SENSORY_DESKTOP_RESEARCH.md#getrennte-plastizit%C3%A4t-f%C3%BCr-motorische-verst%C3%A4rkung-und-abschw%C3%A4chung) · [Lean-Schranken](https://github.com/SirGator/NERVA_Math/commit/57f8523)

Die optionale Regel speichert einen lernenden LTP- und
LTD-Faktor je aktiver motorischer Afferenz. Eine
postsynaptische Feuerratenspur und der konfigurierte
motorische Grundfaktor gehen getrennt in den effektiven
Lernfaktor ein. Nach 1.200 Replay-Fenstern hatte die
adaptive Variante mehr Motorgewicht und mehr Muster
als die feste LTD-Skalierung. Der bisherige Kontrollarm
hatte in beiden Seeds die größte Vielfalt. Die geplante
physische Prüfung bleibt als separates Experiment
eingeordnet.
[Adaptive Motorplastizität und Replay](https://github.com/SirGator/NERVA_Modell/blob/daca504/research/SENSORY_DESKTOP_RESEARCH.md#lokale-anpassung-der-motorischen-lernempfindlichkeit)

Lean prüft, dass die Anpassung im vorgegebenen Intervall
bleibt und bei konstantem lokalem Lernvorschlag der
gewichtete Fehler pro Vorschlag schrumpft. Die realen
CPU-Checkpoints der Versionen 1 bis 4 wurden mit der
erweiterten Lernregel bytegenau erneut gespeichert.
[Kontraktionsschranke](https://github.com/SirGator/NERVA_Math/commit/9a2ef4c)

Der unabhängige Debian-Lauf ist bei 518,4 kumulierten
Modellsekunden gesichert und läuft im dritten Block.
Im zweiten Block traten in 2.400 geprüften Fenstern
keine Gerätebefehle auf. Im getrennten physischen
Vergleich mit Seed 54 steigerte die Nutzungshemmung
die Klickzahl über 1.200 Fenster von 142 auf 425.
Gleichzeitig sank die Zahl der wirksamen Ortsänderungen
von 1.165 auf 855. [Gastlauf](https://github.com/SirGator/NERVA_Modell/blob/daca504/research/SENSORY_DESKTOP_RESEARCH.md#vollst%C3%A4ndiger-120-sekunden-block-und-dosierte-motorprobe) · [Physischer Vergleich](https://github.com/SirGator/NERVA_Modell/blob/daca504/research/observatory/DESKTOP_MOTOR.md#lokale-nutzungshemmung-f%C3%BCr-klicks-und-radaktionen)

Im vollständigen physischen Vergleich nahm die Vielfalt
in beiden Seeds zu (341 auf 447 und 356 auf 527 Muster).
Die Klickhäufigkeit und die Zahl wirksamer Zeigerbewegungen
änderten sich je nach Seed in unterschiedliche Richtungen.
[Beide Gerätevergleiche](https://github.com/SirGator/NERVA_Modell/blob/a39a754/research/observatory/DESKTOP_MOTOR.md#lokale-nutzungshemmung-f%C3%BCr-klicks-und-radaktionen)

Der Vergleich derselben Bilder in zwei gesicherten
Modellzuständen zeigte, dass sowohl die Szene als auch der
fortgeschriebene Zustand zur motorischen Stille beitrugen.
Motorische Homöostase mit Eingangs-Sollwert 35 und einer
Eigenstromgrenze von null erzeugte beim gehaltenen
Abmeldedialog 66, 62 und 63 aktive Fenster von je 72 an
drei Blockgrenzen derselben Trajektorie. Bei 50 und mit
schwarzem Kontrollbild blieb die Ausgabe aus. Der physische
Vergleichslauf blieb im zweiten und dritten Block stumm und
wurde vom gesicherten Stand nach 638,4 Modellsekunden
fortgesetzt.
[Szenenvergleich und lokale Regel](https://github.com/SirGator/NERVA_Modell/blob/81c9938/research/SENSORY_DESKTOP_RESEARCH.md#szenenwechsel-und-motorische-erregbarkeit-nach-l%C3%A4ngerer-stille)

Für die exakte lokale Regel zeigt Lean, dass eine leise
Zelle bei zu geringem Eingang ihren Eigenstrom erhält.
Bei ausreichendem Eingang, positiver Anpassungsrate und
negativem Eigenstrom nähert ein Wartungsschritt den Strom
der Null, wenn sie als Obergrenze eingestellt ist.
[Formale Bedingungen](https://github.com/SirGator/NERVA_Math/commit/bb8d248)

Im gepaarten Offline-Gastversuch mit echten Geräteereignissen
erzeugte der Sollwert 35 in 146 von 160 Fenstern einen Befehl,
bei Sollwert 50 war es ein Fenster. Der Ausgangscheckpoint
und die Startpixel waren gleich. Beide Kamerafolgen ergaben
im Replay bytegleiche Endcheckpoints. Die Probe belegt eine
kurzfristige Reaktivierung unter physischer Rückkopplung.
Der Nutzen für kontinuierliches Lernen bleibt offen.
Im Minutenvergleich ergaben Sollwert 35 und 50 unter
eingefrorenen Gewichten 1.184 beziehungsweise ein aktives
Fenster. Die Bildprüfung zeigte, dass 1.182 der 1.184
Ausgaben bei 35 in der Debian-Anmeldung entstanden. Der
Anwendungsversuch startet dort aus einer offenen
Mousepad-Sitzung und stoppt vor der nächsten Ausgabe,
sobald die Kamera den Sitzungsdialog erfasst.
[Physische Motorproben und Bildprüfung](https://github.com/SirGator/NERVA_Modell/blob/ca85a13/research/SENSORY_DESKTOP_RESEARCH.md#motorische-hom%C3%B6ostase-mit-realer-desktop-r%C3%BCckkopplung)

Die halbierte motorische LTD erhöhte nach je einer physischen
Modellminute die Motorgewichtssumme in beiden Netzstarts.
Die Zahl verschiedener Handlungsmuster sank von 547 auf
280 und von 583 auf 342. Im ersten adaptiven Gastarm
erreichte Seed 54 bei 435 Mustern eine Motorgewichtssumme
von 141,590.
[Beide Plastizitätsproben](https://github.com/SirGator/NERVA_Modell/blob/96c775f/research/SENSORY_DESKTOP_RESEARCH.md#feste-motorische-ltd-in-zwei-gepaarten-gastl%C3%A4ufen)

Die motorische Rückkopplungsprobe unterstützt jetzt die
bereits aktive lokale STDP-Regel bei fester Topologie.
Im kontrollierten Replay erzeugte der Lernarm bei Sollwert 35
in 147 von 160 Fenstern Befehle. Bei Sollwert 50 blieb er
stumm. Ein Neustart nach Fenster 80 erhielt im Lernarm die
identische Befehlsfolge und den identischen Endzustand.
Bei einem gehaltenen Mousepad-Bild änderte die zusätzlich
aktivierte Metaplastizität die Zahl aktiver Fenster bei
Sollwert 35 von 158 auf 159 und bei Sollwert 50 von 48
auf 62. Der kombinierte Arm mit Sollwert 35 behielt seine
Trajektorie bei einem Checkpoint-Neustart exakt bei.
[Lernvergleich und Checkpoint-Test](https://github.com/SirGator/NERVA_Modell/blob/c1e47d0/research/SENSORY_DESKTOP_RESEARCH.md#motorische-hom%C3%B6ostase-mit-aktivem-lokalem-lernen)

Im unveränderten Langzeitgast ist der vierte Block bis
758,4 Modellsekunden gesichert. Die jüngsten drei Blöcke
enthielten zusammen 7.200 geprüfte Fenster ohne Gerätebefehl.
