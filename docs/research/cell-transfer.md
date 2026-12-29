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
