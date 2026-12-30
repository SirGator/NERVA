# Welche Zellen tragen den Unterschied zwischen zwei Vorgeschichten?

[Allen et al.](https://pubmed.ncbi.nlm.nih.gov/26843637/) untersuchten die
Reihenfolge von Geruchsreizen und beobachteten unter anderem Zellen,
deren Antwort vom Reiz und dessen Position abhing.
[Eine Studie zum verbalen Kurzzeitgedächtnis](https://pubmed.ncbi.nlm.nih.gov/24828642/)
unterscheidet Information über die Elemente von Information über ihre
Anordnung. Daraus ergibt sich für NERVA eine experimentelle Frage.
Welche veränderten Zustände wirken sich bei gleichem weiterem Verlauf
auf die Ausgabe aus?

## Versuch an einem eingefrorenen Graphen

1. Einen gemeinsamen Anfang mit `continuous_tick_point` markieren.
2. Verlauf A ausführen und einen zweiten Punkt speichern. Auf den
   Anfang zurückgehen und den gleich langen Verlauf B ausführen.
3. An einer Kopie des Versuchszustands mit `copy_cells_from` für die
   ausgewählten Zellen Aktivität, vorige Aktivität und ggf. langsamen
   Zustand aus dem anderen Verlauf übernehmen.
4. Über `restore_continuous_tick_point` in derselben Ausführung
   fortfahren. Der weitere Reiz und die Dauer sind in allen Varianten
   identisch. Auswahl über die Reihenfolge von `neuron_ids()` treffen.
5. Beide Richtungen testen, außerdem keine, alle und komplementäre
   Zellgruppen sowie zwei identische Vorgeschichten als Kontrolle.

Die Methode ändert ausschließlich den gespeicherten Empfängerpunkt.
Unterschiedliche Uhren, Schritte, Maskenlängen, Graphen oder
unvereinbare Parameter führen vor einer Änderung zum Fehler. Ein
Wiederherstellen berechnet Routing aus den aktuellen Aktivitäten.
Kurzzeitspuren, Übertragungszustände, Depression und Zufallsstrom
bleiben beim Empfänger. Eine umgebende Laufzeit muss auch ausstehende
Reize, Freisetzungshistorien und eigene Uhren korrekt verzweigen.

Alle Zellen aus B bei Synapsen aus A können eine andere Wirkung haben
als B selbst. Mischzustände müssen aus natürlichen Verläufen nicht
erreichbar sein. Eine Entscheidungsänderung belegt einen Effekt dieser
Intervention im getesteten Zustand. Allein daraus lassen sich weder der
einzige Speicherort noch ein biologischer Mechanismus ableiten. Im
regulären Betrieb gibt es keine zusätzlichen Punkte oder Kopiervorgänge.

~~~sh
cargo test --release --locked --test iterative_execution saved_cell_transfer
~~~

## Auf der GPU

`CudaActivityStream::copy_cells_from` übernimmt die ausgewählten
Zellzustände aus einem Punkt derselben laufenden Ausführung bei
gleichem Zählerstand. Die Auswahl folgt ebenfalls `neuron_ids()`.
Für die GPU stellt man zuerst den Empfänger mit `restore_point`
wieder her und überträgt dann die ausgewählten Zellen in die laufende
Trajektorie. Die beiden gespeicherten Punkte bleiben unverändert.

Der Kernel aktualisiert die momentane Aktivität, den optionalen
langsamen Zustand und die davon betroffenen Beobachtungsausgänge.
Er lässt die detektierten Spitzen, Bereitschaftsflags, gehaltenen
Signale und Spurwerte beim Empfänger. Die vorherige Aktivität ist im
GPU-Lauf ein Arbeitspuffer, der vor dem nächsten Lesen überschrieben
wird. Die Intervention verbraucht keinen Schritt. Nur die Maske
wird übertragen, die neuronalen Zustände bleiben auf dem Gerät.

Der Test kontrolliert alle 16 Teilmengen eines Graphen mit vier Zellen,
abweichender Portreihenfolge und einer unbeobachteten Zelle jeweils mit
und ohne langsamen Zustand. Er prüft auch die Wirkung der Spuren bei
gleicher Aktivität und die Ablehnung fremder Punkte, ungleicher
Zeitstände und falscher Maskenlängen.

~~~sh
cargo test --release --locked --test cuda_activity --features cuda,training,tensor \
  cuda_activity_cell_transfer -- --ignored
~~~
