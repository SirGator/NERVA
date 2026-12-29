/goal Untersuche in NERVA, wann eine gelernte Regel übertragbar bleibt, wann ihr Abruf scheitert und welche Spuren nach weiterem Lernen erhalten sind.

## Leitfrage

**Wie muss sich ein neuronales Netz organisieren, damit erlernte Zusammenhänge stabiler sind als einzelne erlernte Informationen?**

Entwickle dafür einen reproduzierbaren Forschungsbereich in NERVA. Verfolge dieselben
Fähigkeiten vom ersten Lernen über neue Erfahrungen bis zum Wiederabruf und
Wiedererlernen. Finde mindestens einen kontrollierten Vergleich, in dem eine
Beobachtung zwischen konkurrierenden Erklärungen unterscheidet. Ein belastbarer
Gegenbefund ist ein vollwertiges Ergebnis.

Beginne mit dem vorhandenen direkten Graphen von NERVA Token. Untersuche die
vorhandenen Zellfunktionen, Synapsen, Zustände, Verbindungen und Lernverfahren.
**Führe in dieser Untersuchung keine neuen Zellfunktionen ein. Die adaptive API
bleibt vollständig außen vor.** Halte die erste Architektur fest. Erweitere bei
Bedarf Messinstrumente, Versuchssteuerung, Exporte und Tests. Jede Änderung am
Messpfad muss die unveränderte Referenzausgabe reproduzieren.

## 1. Vier Arbeitshypothesen

Beurteile jeweils eine klar benannte Fähigkeit in einer Aufgabenfamilie, zu
einem Messzeitpunkt und unter festgelegten Abrufbedingungen. Ein Graph kann
gleichzeitig einen Operator übertragen, einen Namen ersetzen und das Ende
einer Antwort verfehlen.

| Hypothese | Welche Beobachtung spricht dafür? | Welche Gegenprobe könnte die Deutung ändern? |
| --- | --- | --- |
| **Auswendig gelernt** | Geübte Zuordnungen gelingen. Bei kontrolliert neuen Inhalten wiederholt das Netz vertraute Antworten, obwohl sich die richtige Lösung ändert. | Zeige, dass die neuen Zeichen erkannt und ausgegeben werden können. Prüfe neue Kombinationen, vertauschte Rollen und eine alternative Formulierung. |
| **Verstanden** | Eine Regel liefert auf neuen Inhalten korrekte Antworten. Geänderte Voraussetzungen verändern die Lösung gezielt. Aus unabhängigen Hinweisen lässt sich dieselbe Lösung rekonstruieren. | Entferne mögliche Abkürzungen durch Wortlaut, Position, Häufigkeit und Kopieren. Prüfe eine weitere Darstellung mit neuen Beispielen. |
| **Zugriff verloren** | Zuvor belegter Transfer bricht ein. Dieselben verlorenen Fälle und neue Regelanwendungen gelingen wieder, wenn eine gezielte Änderung der Abrufbedingungen die passende Dynamik herstellt. | Vergleiche mit Scheininterventionen, unspezifischer Leistungssteigerung und Graphen ohne frühere Regelerfahrung. Prüfe, ob die Hilfe selbst die Lösung liefert. |
| **Entverstanden** | Nach weiterem Lernen verschwindet ein zuvor übertragbarer funktionaler Zusammenhang. Geprüfte Abrufhilfen, Rekonstruktion und regelbezogene Wiederlernversuche liefern trotz wirksamer Kontrollen keinen belastbaren Restnachweis. | Jede spezifische Wiederkehr ohne Zieltraining oder ein reproduzierbarer Lernvorsprung für genau diese Regel schwächt die Vermutung vollständiger Zerstörung. |

„Entverstanden“ ist hier eine **Arbeitsdefinition** für die tatsächliche Zerstörung
eines erlernten funktionalen Zusammenhangs durch weiteres Lernen. Der Ausdruck
ist kein etablierter neurowissenschaftlicher Fachbegriff. Endlich viele erfolglose
Versuche können vollständige Zerstörung nicht beweisen. Gib stets die geprüften
Bedingungen und die Grenze der Messgenauigkeit an.

### Entscheidungsweg

Prüfe zuerst den geübten Fall. Bei Erfolg prüfe Transfer. Scheitert er, lautet
der Befund zunächst „Verständnis nicht nachgewiesen“. Gelingt er, untersuche
Rekonstruktion und Gegenbeispiele. Belege vor dem Weiterlernen, welche Fähigkeit
tatsächlich vorhanden war. Bleibt sie erhalten, miss ihre Stabilität. Geht sie
verloren, prüfe zuerst Abruf ohne Lernen, dann gezielte Eingriffe und zuletzt
Wiedererlernen auf unabhängigen Kopien. Erlaube Teilverluste, gemischte Muster
und das Urteil „nicht entscheidbar“.

## 2. Beginne mit überprüfbaren Befunden

Lies in `Nerva_Tokens/docs/benchmarks/` die folgenden Berichte samt Protokollen,
Prüfskripten und Archiven. Die Zahlen dienen als Referenz für die Auswertung.
Sie stammen aus verschiedenen Versuchen und dürfen nicht zusammengezählt werden.

- [Variablennamen][programs]. Im Entwicklungsversuch mit wechselndem Wortlaut
  stimmen bei 256 Aufgaben mit unbekannter Variable Operator und Zahl jedes Mal.
  Der Name stammt 256-mal aus dem Training. Trenne also die Operation vom
  Einsetzen des konkreten Namens.
- [Neuartige Kategorienpaare][transfer]. Bei identischen Übungsbatches gelingen
  mit verteilter Wiederholung 1.556 von 2.640 ungeübten Gruppen, mit einem
  Block 171. In 16 von 20 neuen Starts gewinnt die verteilte Folge. Prüfe
  weiterhin den Abstand zur letzten Übung als mögliche Erklärung.
- [Weiterlernen][categories]. Nach L gefolgt von R fällt die Zahl vollständig
  gelöster L-Gruppen in drei Entwicklungsstarts von 382/396 auf 0/396.
  Abwechselnde Übung erhält am Ende 370 L- und 376 R-Gruppen. Prüfe bei
  verlorenem Gruppenerfolg auch die einzelnen Entscheidungen.
- [Letztes Update der Jahreszahlaufgabe][years]. Bei derselben kurzen Frage
  fallen zwischen Update 5.279 und 5.280 die Treffer von 116/220 auf 13/220.
  Mehrere Größen ändern sich gleichzeitig. Im Endmodell lässt sich der
  Retentionskoeffizient R isoliert auf den früheren Wert setzen.
- [Interne Information und Ausgabe][evidence]. In H95 erkennt eine gesondert
  trainierte Auslese 178/192 Verben, der native Ausgang unter acht Verben
  24/192. Prüfe getrennt, was sich aus Zuständen vorhersagen lässt und was
  der Graph selbst reproduzierbar ausgibt.

### Erste ausführbare Kontrolle

Reproduziere zuerst aus den archivierten Antworten den folgenden Vergleich.
Führe diese Befehle im Token-Repository am [Referenzstand][token] aus.

~~~sh
tools=docs/benchmarks/tools
p=docs/benchmarks/dialog-year-copy/interventions
python3 -B "$tools/dialog_year_steps.py" "$p/tail.json.gz" "$p/epoch45.json.gz" \
  "$p/steps.json.gz" --last "$p/last.json.gz"
python3 -B -m unittest discover -s "$tools" -p 'test_dialog_year_steps.py'
python3 -B "$tools/dialog_word_category_check.py" docs/benchmarks/dialog-words/bridge-check.json.gz
~~~

Verfolge alle 220 Fragen über die drei Zustände. Für den Eingriff `100`
wird allein R auf den Wert von 5.279 gesetzt. Die übrigen Änderungen des
letzten Updates bleiben wirksam. Fordere alle vier Ziffern und das Stoppsignal.

| Vor 5.280 | Nach 5.280 | Fragen | Davon nach Eingriff richtig |
| --- | --- | ---: | ---: |
| richtig | falsch | 108 | 75 |
| richtig | richtig | 8 | 6 |
| falsch | richtig | 5 | 3 |
| falsch | falsch | 99 | 52 |
| Gesamt | | 220 | 136 |

Damit kehren **75 von 108** verlorenen Antworten zurück. 33 fehlen weiterhin.
52 andere Fälle gelingen erst im dritten Zustand. Berichte dieselbe Zerlegung
bei jedem späteren Eingriff. Der historische Parameterwert ist zusätzliche
Information. Dieser rückblickende Vergleich belegt die Wirkung eines Eingriffs
auf das Kopieren. Die Frage nach erhaltenem Regelwissen bleibt offen.

## 3. Baue einen Vergleich von Einzelinformation und Regel im selben Netz

Verwende die [beiden Lernwelten][worlds] als Ausgangspunkt. Trainiere je
Initialisierung zwei anfangs gleiche Graphen. X und Y bedeuten in beiden
Welten `1.` und `2.`. In Welt 12 gilt M → `1.` und N → `2.`, in Welt 21
umgekehrt. Der Graph erhält keine Weltkennung. Eine identische Frage kann
deshalb je nach Lernerfahrung eine andere Antwort erfordern.

### Drei getrennte Fähigkeiten

| Aufgabe | Beispiel für den Piloten | Was bestimmt die Lösung? |
| --- | --- | --- |
| Einzelinformation F | `ABM\|CDN!AB` | Die im Training zufällig und ausgeglichen vergebene Eigenschaft von AB. M und N sind hier Ablenkung. |
| Regel R | `ABM\|CDN?AB` | Die zum erfragten Namen gehörende Kategorie und die in der jeweiligen Welt gelernte Bedeutung. |
| Rekonstruktion | `AB=EF\|EFM\|CDN?AB` | Der Verweis von AB auf EF und die Kategorie von EF. Die direkte Angabe zur Kategorie von AB fehlt. |

Die Zeichen `!` und `?` sind ein Vorschlag für zwei erlernbare Fragetypen.
Tausche ihre Rollen über Starts aus. Lose für F pro Name einen festen Wert
aus. Balanciere Anfangszeichen, Positionen und Kategorien so, dass keines
dieser Merkmale allein den Wert vorhersagt. Prüfe auch eine zweite Belegung
der Fakten bei gleicher Regel. Verwende je Graph gleich viele Fälle mit
übereinstimmenden und widersprechenden F- und R-Antworten.

### Beispiel für einen Test des Aufgabengenerators

Angenommen, AB hat in beiden Welten den festen Wert `2.`. Die folgenden
sechs Zeilen sind erwartete Lösungen für einen Test des Generators.

| Eingabe | Welt 12 | Welt 21 | Was wird geprüft? |
| --- | --- | --- | --- |
| `ABM\|CDN!AB` | `2.` | `2.` | Der gelernte Fakt ist unabhängig von der Lernwelt. |
| `ABN\|CDN!AB` | `2.` | `2.` | Beim Fakt bleibt eine Änderung der Kategorie wirkungslos. |
| `ABM\|CDN?AB` | `1.` | `2.` | Die Regel verlangt unterschiedliche Antworten auf dieselbe Eingabe. |
| `ABN\|CDN?AB` | `2.` | `1.` | Der Wechsel der relevanten Kategorie kehrt die Antwort um. |
| `AB=EF\|EFM\|CDN?AB` | `1.` | `2.` | Der Verweis auf EF führt zur Kategorie M. |
| `AB=CD\|EFM\|CDN?AB` | `2.` | `1.` | Nur das Verweisziel wechselt. Beide Kategorien bleiben an ihrem Platz. |

### Versuchsbedingungen

1. **Gleiche Ausgangsbedingungen.** Verwende für F und R dieselben Antwortzeichen,
   Längen, Portbedingungen und möglichst dieselben Eingaben bis auf den
   Fragetyp. Gleiche die Zahl der abgefragten Ziele, Übungshäufigkeit,
   Reihenfolge und Abstände ab. Zähle zusätzlich, wie oft andere Beispiele
   dieselbe Regel stützen. Variiere die Zahl verschiedener Beispiele bei
   gleicher Gesamtzahl, um den Nutzen geteilter Information zu untersuchen.
2. **Vergleich der Stabilität.** Prüfe F und R zuerst auf denselben bekannten
   Namen mit neuen Anordnungen. Lege ein gleich großes, gepaartes Prüffeld
   für beide Aufgaben fest. Verwende pro Namenspaar gleich viele Fragen
   und dieselbe Anforderung an eine vollständige Gruppe. Vergleiche
   zusätzlich den Erhalt der Regel auf vollständig neuen Namen.
   Ein beliebiger Fakt über einen völlig ungeübten Namen ist ohne Hinweis
   unbestimmbar und dient als Negativkontrolle.
3. **Echter Transfer.** Trenne neue Reihenfolge, neue Namen aus bekannten
   Zeichen, nie gemeinsam geübte Kategorien, neue Formulierungen und längere
   Abhängigkeiten. Reserviere auch Kombinationen mehrerer Änderungen. Halte
   etwa AB und BA im selben Datenteil. Prüfe, dass alle nötigen Zeichen
   einzeln lesbar und ausgebbar sind. Trainiere den Tokenizer ausschließlich
   an Trainingsdaten.
4. **Gegenproben.** Vertausche die beiden Namen, nur den abgefragten Namen,
   nur seine Kategorie und nur die fremde Kategorie. Prüfe jeweils die
   erwartete Änderung oder Invarianz. Werte für den historischen R-Test alle
   vier Belegungen, beide Fragen und beide Welten gemeinsam als 16 Antworten.
   Wiederhole den Vergleich mit zufällig vertauschten Antwortzeichen.
5. **Rekonstruktion.** Übe die Verweisform mit anderen Namen und getrennten
   Kombinationen. Lasse die konkrete Testkette ungesehen. Vertausche das
   Verweisziel bei unveränderten übrigen Angaben. Entferne das Bindeglied,
   setze einen gleich langen irrelevanten Hinweis ein oder erzeuge einen
   Widerspruch. Teste in einer zweiten Variante einen alten Fakt über einen
   neu verknüpften Alias ohne dessen Zielwert in der Eingabe. Trenne damit
   Ableitung aus externen Angaben vom Zugriff auf eine gespeicherte Zuordnung.
6. **Prüfe Abkürzungen.** Miss Mehrheitsantwort, letzter Hinweis, erste Position,
   Kopieren und Nachschlagen geübter Paare auf denselben Fällen. Erzeuge
   gezielt Aufgaben, an denen jede Strategie scheitern müsste. Verwende bei
   mehrdeutigen Eingaben beide möglichen Welten. Fordere eine Antwort wie
   „unbekannt“ nur bei zuvor gelernter Konvention.

Implementiere einen unabhängigen, deterministischen Löser nur für die
Datenerzeugung und Prüfung. Er darf weder die nächste Ausgabe einschränken
noch dem Netz während der Messung ein Zwischenergebnis liefern. Bewahre
die ungefilterte freie Ausgabe auf. Werte bei strukturierten Antworten
zusätzlich die einzelnen Felder, falsche bekannte Namen, ungültige Zeichen,
vorzeitigen Stopp und Erreichen des Längenlimits aus.

## 4. Verfolge die Lernbiografie derselben Graphen

Beginne mit einer kleinen CPU-Reproduktion und dem Vergleich L gefolgt von R
gegen abwechselnde Übung. L bezeichnet im [Kategorienversuch][categories]
M/N nur an Position eins, R nur an Position zwei. Verwende im neuen Versuch
eindeutige Feldnamen für die Aufgabenfamilie, die Regel und den
Retentionskoeffizienten. Führe erst danach den gemeinsamen F/R-Versuch durch.

| Stand | Aktion | Messung |
| --- | --- | --- |
| `C0` | Speichere den initialen Graphen und alle Zufallszustände. | Ausgangsleistung, Antwortverteilung und mögliche Vorlieben. |
| `CA` | Lerne A mit Fakten, Regel und geübter Verweisform. | Geübte Fälle, unabhängiger Transfer, Rekonstruktion und vollständige Gruppen. |
| `CAB(t)` | Verzweige von genau demselben `CA` in getrennte Lernfolgen B. | Miss nach vorab bestimmten Abständen A und B, einschließlich direkt vor und nach Phasenwechseln. |
| `CAB` | Verwende den vorab bestimmten Endpunkt von B. | Erhalt, Verluste, neue Erfolge und aktueller Transfer. |
| `CI(j)` | Starte jede Abrufprüfung j von einer frischen Kopie desselben `CAB`. | Welche verlorenen Fälle und neuen Anwendungen gelingen ohne neues Zieltraining? |
| `CA2(t)` | Lerne A auf weiteren, unbehandelten Kopien von `CAB` erneut. | Lernkurve alter Fakten, Regeltransfer auf neue Fälle, Rekonstruktion und Erhalt von B. |

Vergleiche bei B folgende Bedingungen.

- Gleich lange Ausführung ohne dauerhaftes Lernen und eine unveränderte
  Referenz mit erneutem Laden. Das deckt Zustandsverlust und Messfehler auf.
- Weiteres Training auf A als Kontrolle für Instabilität innerhalb der Aufgabe.
- Unabhängige Inhalte bei gleicher Zahl von Updates und bewerteten Zielen.
- Ähnliche Inhalte mit gemeinsamen Zeichen und neuen, eindeutigen Zuordnungen.
- Gezielter Konflikt, einmal nur für Fakten und einmal nur für die Regel.
  Mache bei zwei gültigen Kontexten klar, welcher gemeint ist. Kennzeichne
  einen unmarkierten Wechsel derselben Zuordnung als Überschreiben. Hier
  können beide Antworten unter derselben Eingabe nicht gleichzeitig gelten.

Prüfe für jede B-Folge automatisch, welche Fakten, Regeln oder Prüffragen
von A direkt oder indirekt erneut geübt werden. Weise solche Wiederholungen
aus und trenne ihren Effekt vom Erhalt ohne Auffrischung. Bei den
widerspruchsfreien Vergleichen bleibt die richtige Antwort auf A unverändert.

Halte Prüfungen vom weiteren Lernen getrennt. Prüfe auf Kopien mit frischer
Sitzung und zusätzlich mit bewusst fortgesetzter Sitzung. Unterscheide
laufende Aktivität, kurzlebige Synapsenspuren, dauerhafte Parameter,
Topologie, Optimierer und die Position im Lernplan. Kontrolliere durch
Vergleich mit einem ununterbrochenen Lauf, was ein Checkpoint tatsächlich
wiederherstellt. Wenn ein Export nur Inferenz erlaubt, verwende für die
Fortsetzung den vollständigen Trainingszustand oder einen verifizierten
deterministischen Wiederholungslauf.

Erreicht A den festgelegten Transfer zu keinem Zeitpunkt, berichte zunächst
die Erwerbsgrenze. Teste Lesbarkeit, Bindung, Ausgabe und Trainingsreihenfolge
getrennt. Ein später niedriger Wert belegt dann keinen Verlust dieser Fähigkeit.
Wenn B keinen Verlust auslöst, berichte die erreichte Stabilität und prüfe die
nächste vorher definierte Belastungsstufe. Suche keinen besonders schlechten
Zwischenstand für das Hauptergebnis aus.

## 5. Miss fünf Eigenschaften zusätzlich zur Trefferquote

Speichere pro Aufgabe eine stabile ID. Sei `S_A` die Menge der an `CA`
korrekten Fälle, `S_B` die am Ende von B korrekten Fälle und `L = S_A ∖ S_B`
die verlorene Teilmenge. Verwende dieselbe Definition für vollständige
Gruppen. Protokolliere alle vier Übergänge richtig–richtig, richtig–falsch,
falsch–richtig und falsch–falsch. Ist eine Bezugsmenge leer, gib „nicht
bestimmbar“ samt Nenner aus.

| Eigenschaft | Hauptmessung | Zusätzlich ausweisen |
| --- | --- | --- |
| Generalisierung | Anteil vollständig gelöster zurückgehaltener Gruppen je Transferart. | Einzeltreffer, Wechsel und Invarianz unter Gegenproben, Abstand zu geübten Fällen und einfachen Strategien. |
| Rekonstruktion | Anteil zuvor direkt verlorener Fälle mit richtiger indirekter Antwort und richtigem Wechsel bei geänderter Prämisse. | Ergebnis auf allen geeigneten Fällen, auf ganz neuen Ketten und mit entfernten oder gestörten Hinweisen. |
| Robustheit | Anteil zuvor korrekter Gruppen, die je Eingriffsart und Stärke korrekt bleiben. | Ganze Dosis-Wirkungs-Kurve, Fläche im vereinbarten Bereich, Zahl betroffener Zellen oder Kanten und erster vorab definierter Einbruch. |
| Erhalt | `E = Anzahl(S_A ∩ S_B) / Anzahl(S_A)` für F und R getrennt. | Absolute Trefferänderung, neue Gewinne, schlechtester und letzter Messpunkt, Fläche über der Lernzeit und Lernerfolg auf B. |
| Wiedererlernbarkeit | Zahl neu benötigter Zielbeispiele bis zu demselben stabilen Leistungsziel. | Updates, Takte, Rechenzeit, Lernkurve, Anteil der Läufe am Ziel und Transfer auf unberührte Fälle. |

**Primäre Prüfung der Leitfrage.** Bilde pro gepaartem Start die Differenz
`E_Regel − E_Fakt` auf vergleichbaren Prüfeinheiten. Ziehe davon dieselbe
Differenz im Kontrollzweig ohne dauerhaftes Lernen ab. Lege vorab einen
B-Zweig als Hauptvergleich fest, vorzugsweise die ähnliche, widerspruchsfreie
Folge. Ein positiver Wert spricht für relativ besseren Regelerhalt. Berichte
beide Ausgangsniveaus, die Rohwerte und zusätzlich den Vergleich für Fälle,
die der Graph bei `CA` in beiden Aufgaben löste. Prüfe Boden- und
Deckeneffekte sowie die Stabilität bei vergleichbaren Abständen zwischen
richtiger und stärkster falscher Antwort vor B. Fordere zusätzlich
erhaltenen Transfer auf neue Inhalte. Ein Vorteil, der nur dadurch entsteht,
dass B kaum gelernt wird, genügt nicht.

## 6. Unterscheide spontanen Abruf, technische Wiederherstellung und neue Information

Verwende für jede Intervention eine eigene Kopie. Beginne mit einer
unveränderten Wiederholung und einem technisch gleichen Scheineingriff.
Trainiere in dieser Phase keine Parameter. Prüfe nach jeder Manipulation
auch zuvor erhaltene Aufgaben, neue Transferfälle und B. Löse eine
Kontrollaufgabe stets aus demselben Anfangszustand. Schließe aus, dass ein
vorheriger Test die Antwort in einer noch aktiven Spur hinterlassen hat.

1. **Natürlich verfügbarer Abruf.** Prüfe Ruhe, definierte Pausen, frische
   Sitzung, geänderten Wortlaut und einen passenden Kontext ohne Zielwert.
   Vergleiche einen fremden, einen gleich langen bedeutungslosen und keinen
   Kontext. Prüfe, ob die Hilfe gezielt zur gesuchten Regel passt.
2. **Dynamik.** Setze Aktivität und vergängliche Synapsenspuren einzeln und
   gemeinsam zurück. Variiere mit vorhandenen Schaltern Lese- und
   Schreibvorgänge sowie die freien Takte bis zur Antwort. Prüfe, ob das
   Verhalten nach Rücknahme des Eingriffs reproduzierbar zurückkehrt.
3. **Technische Wiederherstellung.** Tausche vorhandene Parametergruppen
   zwischen `CA` und `CAB` getrennt und kombiniert. Prüfe auch die umgekehrte
   Richtung. Ein alter Parameter, eine alte Spur oder ein alter Teilgraph
   kann Wissen wieder einbringen. Protokolliere Quelle und Umfang. Das
   vollständige Laden von `CA` ist eine positive Funktionskontrolle.
4. **Robustheit und Ursachen.** Störe getrennt Aktivität, Synapsen und
   vorhandene gemeinsame Parameter. Vergleiche mehrere Stärken ab null,
   verschiedene Zufallsziehungen und gezielt ausgewählte Komponenten mit
   gleich vielen zufälligen Komponenten ähnlichen Grades und ähnlicher
   Aktivität. Wähle Ziele nur auf Entwicklungsdaten. Prüfe eine unabhängige
   Fähigkeit als Kontrolle für einen globalen Ausfall.
5. **Interne Information.** Vergleiche die native freie Ausgabe mit
   Zielabständen am Ausgang und einer einfachen, getrennt trainierten
   Auslese. Friere eine an `CA` kalibrierte Auslese für `CAB` ein. Prüfe
   daneben eine neu kalibrierte Auslese auf getrennten Fällen, mit
   vertauschten Labels und am untrainierten Graphen. Eine gute Auslese
   zeigt decodierbare Information. Erst ein kontrollierter Eingriff kann
   zeigen, ob diese Information die native Entscheidung beeinflusst.

Sei `S_j` die Menge korrekter Fälle nach Eingriff j.
Miss die Rückkehrquote `|L ∩ S_j| / |L|` und zähle, wie viele
der an `CAB` richtigen Antworten dabei ausfallen. Vergleiche dieselben IDs
mit der Scheinkontrolle. Veröffentliche keine nachträgliche Kombination der
jeweils besten Hilfe pro Testfrage als erreichbare Gesamtleistung.

## 7. Prüfe gezielt die Wiedererlernbarkeit

Das ist der Schlüsselversuch nach dokumentiertem Verlust. Lerne unter
identischen Bedingungen erneut. Beginne alle Lernkurven bei null weiteren
Beispielen. Verwende dieselbe Zielregel, eine identische Folge von
Trainingsbeispielen, dasselbe Lernverfahren und dieselben Messzeitpunkte.
Fixiere die Zeichenports vor dem Vergleich. Ein frisch initialisierter
Graph kennt das gleiche Alphabet und erhält keine gelernten Gewichte.

| Ausgangspunkt | Welche Erklärung wird geprüft? |
| --- | --- |
| Unbehandeltes `CAB` nach A und B | Wie schnell kehren Fakten, Transfer und Rekonstruktion zurück? |
| Frisches `C0` desselben Starts | Wie lange dauert der erstmalige Erwerb? |
| Nur B ab `C0` | Hilft die Erfahrung mit B bereits beim Erwerb von A? |
| Gleich langes, fremdes A′ gefolgt von demselben B | Wie viel erklärt allgemeine Vorübung mit der Grammatik, den Zeichen und dem Trainingsverfahren? |

A′ muss mit A in Schwierigkeit, Umfang und Ausgabeformat vergleichbar sein.
Prüfe zusätzlich von denselben Zuständen aus das Lernen einer **neuen**
gleich schwierigen Regel, die weder in A noch in A′ oder B vorkam. Erweitere
dazu bei Bedarf den Satz möglicher Zuordnungen über die beiden Pilotwelten
hinaus. Variiere über Starts, welche Regel zuerst gelernt wird.
Ein Vorteil für jede beliebige Regel kann aus allgemeiner Vorübung
stammen. Besonders aussagekräftig ist ein zusätzlicher Vorteil für die
frühere Regel gegenüber der neuen, der in der A′-Kontrolle ausbleibt.

- Setze im Hauptvergleich Optimierer, Lernrate und Phasenzähler einheitlich
  zurück. Führe die natürliche Fortsetzung als eigenen Vergleich. Trenne bei
  veränderter Topologie den Beitrag der Graphgröße durch eine passende
  Strukturkontrolle. Beginne beim Festgraphen.
- Teile das Wiederlernen in einen Zweig mit den früheren Trainingsbeispielen
  und einen mit ausschließlich neuen Beispielen derselben Regel. Halte
  Testfragen in beiden Zweigen zurück. Miss alte Fakten auf neuen Frageformen.
- Lege pro Fähigkeit ein gemeinsames absolutes Ziel auf der Validierung und
  die Zahl aufeinanderfolgender erfolgreicher Messpunkte fest. Definiere
  `T` als die Zahl der Lernbeispiele bis zum ersten Messpunkt der ersten
  bestätigten Erfolgsserie. Dokumentiere die Restleistung bei null
  Beispielen. Prüfe den Lernzuwachs bei vergleichbarer
  Anfangsleistung und den Abstand zum eigenen Stand vor B gesondert.
- Berichte die Ersparnis `T_frisch − T_wieder` in Zielbeispielen und, wenn
  beide Zeiten beobachtet und `T_frisch > 0`, relativ zum Erstlernen.
  Behalte Läufe ohne bestätigte Erfolgsserie als rechtszensierte
  Beobachtungen in der Auswertung. Zensiere am letzten Messpunkt, ab
  dem sich eine vollständige Erfolgsserie noch beobachten ließ.
  Berichte Zielerreichung bis zum Budget und die mittlere auf diesen
  Horizont begrenzte Wartezeit. Vergleiche auch die Fläche der Lernkurven.
- Bestätige das erreichte Niveau einmal auf einem zuvor unberührten Testteil.
  Prüfe nach erneutem Abstand, ob die Rückkehr anhält und B weiter gelingt.

Schnelleres Wiederlernen ist ein Hinweis auf nutzbare Reststruktur. Es kann
auch durch bessere Ausgangsleistung, gelernte Eingabeformate oder einen
günstigeren Optimierungszustand entstehen. Gib an, welche dieser Erklärungen
der konkrete Vergleich ausschließt und welche offenbleiben.

## 8. Untersuche, welche Organisation den Unterschied erklärt

Gehe von der stärksten beobachteten Trennung aus. Wähle je Folgeversuch
eine konkrete Vermutung und eine Beobachtung, die gegen sie sprechen würde.
Nutze nur Mechanismen, die im untersuchten Modellstand bereits vorhanden
sind.

| Vermutung | Passender Eingriff | Ergebnis, das die Vermutung schwächt |
| --- | --- | --- |
| Vielfältige Beispiele stützen eine gemeinsame Regel. | Halte die Zahl der Präsentationen fest und ändere die Vielfalt der Namen und Kontexte. | Nur die Leistung auf geübten Beispielen steigt. |
| Verteilte Übung schützt Zusammenhänge vor Interferenz. | Vergleiche Block, Verteilung und Durchmischung mit denselben Batches. Gleiche letzte Übung, Lernratenverlauf und Abstand zum Test zusätzlich ab. | Der Vorteil verschwindet bei gleich weit zurückliegender letzter Übung. |
| Ein enger Bereich der Dynamik ermöglicht den Abruf. | Variiere die bereits vorhandenen Koeffizienten einzeln und kombiniert in Kopien um beide Messstände. | Dieselbe Änderung hilft auch bei ungeübten Zuordnungen oder verschiebt nur die häufigste Ausgabe. |
| Mehrere Signalwege tragen dieselbe Beziehung. | Vergleiche einzelne und kombinierte vorübergehende Unterbrechungen bei gleicher Störmenge und kontrollierter Grundaktivität. | Gezielte und zufällige Unterbrechungen zeigen denselben Verlauf oder alle Ausgaben brechen gemeinsam ein. |
| Altes und neues Lernen greifen auf dieselben Komponenten zu. | Bestimme vor B auf unabhängigen Fällen die wirksamen Komponenten. Vergleiche Änderungen durch B und kontrolliere ihre Wirkung durch einzelne Eingriffe. | Der Zusammenhang zwischen Überlappung und Verlust verschwindet bei vergleichbarem Grad, Gewicht und Aktivitätsniveau. |

Dokumentiere die Kette vom Reiz über Aktivität und zeitlichen Verlauf bis
zur tatsächlichen Ausgabe. Miss je nach verfügbarer Instrumentierung
Portaktivität, Abstände zur stärksten falschen Antwort, Signalankunft,
kurzzeitige Spuren, geänderte Gewichte und stabile Kanten-IDs. Trenne
Korrelation, Eingriff und unabhängige Wiederholung. Eine erhaltene Kante
belegt für sich noch keine erhaltene Funktion.

Übertrage den aussagekräftigsten Vergleich anschließend auf eine zweite
Aufgabenform, vorzugsweise die [deutschen Fragen mit erfundenen Namen][names]
oder den Variablennamenversuch. Prüfe dieselbe Vorhersage mit neuen
Oberflächenmerkmalen. Begrenze Schlussfolgerungen auf die untersuchten
Modelle, Aufgaben und Lernbudgets.

## 9. Sichere die Beweiskraft vor dem Hauptlauf

1. **Pilot.** Verwende zunächst wenige gepaarte Starts, etwa drei, für
   technische Tests, Messrauschen, Lernbarkeit, Laufzeit und grobe
   Effektgrößen. Markiere alle bereits betrachteten Beispiele und Starts als
   Entwicklungsmaterial. Bewahre auch ungünstige Verläufe auf.
2. **Vorabprotokoll.** Halte vor der Bestätigung Aufgaben, Splits, Seeds,
   Start- und Endpunkte, Datenbudget, primäre Vergleiche, Mindestleistung
   für Erwerb, relevanten Verlust, stabiles Wiederlernziel, Abbruchregeln
   und kleinste praktisch relevante Effekte in Zahlen fest. Begründe diese
   Werte fachlich und anhand der Pilotstreuung. Lege für Behauptungen
   fehlender Vorteile eine Äquivalenzgrenze fest.
3. **Unabhängige Prüfung.** Plane die Zahl neuer Graphen nach der angestrebten
   Genauigkeit. Ein Graph mit tausenden Fragen ist eine Initialisierung.
   Behandle die zugehörigen Welten, Zweige und wiederholten Abfragen als
   gepaart. Ziehe für Unsicherheitsintervalle ganze unabhängige Starts
   gemeinsam mit allen Armen, beispielsweise per gepaartem Bootstrap.
   Bei wiederverwendeten Namenslisten beschränke die Aussage auf diese
   Listen oder variiere auch die Listen unabhängig.
4. **Entscheidung.** Berichte Einzelergebnisse, Streuung, Effektgrößen und
   vorab festgelegte Intervalle. Begrenze die Zahl der Haupttests und
   berücksichtige Mehrfachvergleiche. Prüfe einen praktisch relevanten
   Wiederlernvorsprung und seine Richtung. Ein breites Intervall um null
   lässt die Frage offen. Erst ausreichend enge Grenzen können relevante
   Vorteile unter den geprüften Bedingungen ausschließen.
5. **Empfindlichkeit.** Erzeuge eine bekannte reversible Abrufstörung durch
   einen vorübergehenden Eingriff in einen erfolgreichen Graphen. Prüfe,
   ob das Verfahren die Rückkehr nach Aufheben des Eingriffs erkennt.
   Verwende außerdem eine ungeübte Zufallszuordnung und einen Zweig mit
   bewusst erhaltener Teilübung als Kontrollen. Versagt eine Kontrolle,
   begrenze die Aussage und verbessere das Messverfahren auf Entwicklungsdaten.
6. **Vollständigkeit.** Zeige für alle Starts, wie viele A erwerben, wie
   viele nach B verlieren und für wie viele eine Rückkehr prüfbar ist.
   Berichte Ergebnisse auf allen Starts und bedingt auf belegten Verlust.
   Schließe unpassende oder fehlgeschlagene Läufe nur nach den festgelegten
   technischen Regeln aus. Jede spätere Hypothese erfordert neue Prüfdaten.

## 10. Arbeitsweise und auszuliefernde Ergebnisse

Prüfe zuerst Arbeitsverzeichnisse, Branches, lokale Änderungen, vorhandene
Messprogramme und Checkpoints. Schütze fremde Arbeit. Nutze in `Nerva_Tokens`
[neural_dialog][dialog], `examples/neural_dialog/` und die bestehenden
Werkzeuge unter `docs/benchmarks/tools/`. Lege den gemeinsamen Forschungsstand
in `NERVA/docs/research/` ab. Nutze `NERVA_Math` nur für klar formulierte,
überprüfbare Aussagen, etwa eine Schranke für die Wirkung einer vorhandenen
Dynamik. Benenne ihre Voraussetzungen und die Verbindung zur Implementierung.
Die [lokale Erholung][local] liefert ein Beispiel für eine getrennte Messung
von Funktionsverlust und Rückkehr in einem anderen Lernverfahren.

Arbeite in überprüfbaren Etappen. **Committe und pushe regelmäßig** nach
jeder abgeschlossenen, getesteten Einheit auf den vorgesehenen
Entwicklungsbranch. Veröffentliche das Vorabprotokoll vor den zugehörigen
Bestätigungsläufen. Halte negative Ergebnisse, Abweichungen und offene
Punkte sichtbar. Nutze für große lokale Rohdaten ein Manifest mit
Prüfsummen und Wiederherstellungsanleitung.

| Etappe | Prüffähiges Ergebnis |
| --- | --- |
| 1. Referenzen | Reproduzierte Übergangstabelle der Jahreszahlen und geprüfter Kategorienvergleich. Liste verwendeter Revisionen und der noch offenen Erklärungen. |
| 2. Messung | Generator mit unabhängiger Sollauswertung, getrennten Datenteilen und Tests auf Überschneidungen, vertauschte Belegungen, fehlende IDs, leere Nenner und vorzeitigen Stopp. |
| 3. Pilot | Vollständiger Verlauf von `C0` bis zur Wiederlernkurve oder nachvollziehbare Grenze des Erwerbs. Aufwand und Empfindlichkeit der Kontrollen. |
| 4. Bestätigung | Vorab festgeschriebenes Protokoll und gepaarte Läufe auf neuen Starts. Alle fünf Messgrößen samt Unsicherheit und Abweichungen. |
| 5. Erklärung | Gezielter Eingriff, Gegenprobe, Prüfung an einer zweiten Aufgabenform und begründete Aussage zur Leitfrage. |

Speichere maschinenlesbar pro Fall mindestens Versuch, Revision, Start,
Welt, Zweig, Phase, Update, Zahl der Lernziele, Checkpoint-Prüfsumme,
Aufgaben- und Gruppen-ID, Datenteil, Eingriff, Stärke, Sollantwort,
Rohantwort und Bewertung. Dokumentiere Rechner, Backend, Laufzeit,
Speicher, Neuronen, Synapsen, trainierbare Parameter, Updates und Takte.
Liefere einen kurzen Befehl für die Auswertung ohne erneutes Training und
einen für die reproduzierbare Erzeugung neuer Läufe. Teste beide Pfade.

Zeige im Bericht eine Übergangstabelle, die Erhaltskurven von F und R,
die Störkurven sowie die Wiederlernkurven aller Kontrollgruppen. Beschreibe
mindestens einen Einzelfall vollständig, vom ursprünglichen Erfolg bis zur
letzten Prüfung. Weise für jede Fähigkeit Beobachtung, mögliche Deutung,
stärkste verbleibende Alternativerklärung und entscheidenden Folgetest aus.

### Schlussfolgerung

Unter welchen konkret gemessenen Bedingungen blieb die Beziehung zwischen
Informationen stabiler als die Einzelinformation? Welche Rolle spielten
Lernfolge, Dynamik und Organisation des Graphen? Was kam ohne Lernen zurück,
was erst nach weiterem Training, und wie groß könnte ein unentdeckter Rest
noch sein? Falls die Daten keine eindeutige Trennung erlauben, benenne
genau den fehlenden Nachweis. Bewerte den Erfolg des Projekts daran, wie
zuverlässig es diese Fragen beantworten kann.

[token]: https://github.com/SirGator/Nerva-Token/tree/fa7f38ddd2f3fc18be8112f019ac5bf694879b3a
[programs]: https://github.com/SirGator/Nerva-Token/blob/fa7f38ddd2f3fc18be8112f019ac5bf694879b3a/docs/benchmarks/dialog-programs.md
[transfer]: https://github.com/SirGator/Nerva-Token/blob/fa7f38ddd2f3fc18be8112f019ac5bf694879b3a/docs/benchmarks/dialog-words-bridge-check.md
[categories]: https://github.com/SirGator/Nerva-Token/blob/fa7f38ddd2f3fc18be8112f019ac5bf694879b3a/docs/benchmarks/dialog-words-category-pairs.md
[years]: https://github.com/SirGator/Nerva-Token/blob/fa7f38ddd2f3fc18be8112f019ac5bf694879b3a/docs/benchmarks/dialog-year-steps.md
[worlds]: https://github.com/SirGator/Nerva-Token/blob/fa7f38ddd2f3fc18be8112f019ac5bf694879b3a/docs/benchmarks/dialog-words-worlds.md
[names]: https://github.com/SirGator/Nerva-Token/blob/fa7f38ddd2f3fc18be8112f019ac5bf694879b3a/docs/benchmarks/dialog-words-zaluko-hints.md
[dialog]: https://github.com/SirGator/Nerva-Token/blob/fa7f38ddd2f3fc18be8112f019ac5bf694879b3a/docs/neural-dialog.md
[evidence]: research/token-evidence-transfer.md
[local]: research/local-recovery.md
