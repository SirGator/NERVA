# Die zeitliche Auflösung einer Eingangszelle

Eine Eingangszelle erhält genau einen Reiz während zweier Takte.
Wir lesen sie nach dem zweiten Takt ab. Die Stärke des Reizes ist
in beiden Fällen gleich. Bei Erholung nach dem ersten Takt geht
ein Teil der Aktivität verloren. Dieser Verlust ist zugleich das Signal
für die Unterscheidung zwischen früh und spät.

Der [Regressionstest](../../tests/continuous_order.rs) verwendet die
vorhandene `ContinuousParams::forward`- und `backward`-Implementierung.
Er vergleicht sie bei 96 Parameterkombinationen mit der
[Rechnung in Lean](https://github.com/SirGator/NERVA_Math/blob/e5fec6e/docs/context-binding.md).
Die absolute Toleranz von \(2\cdot 10^{-7}\) gilt für die getesteten
Werte. Für vier Fälle gibt es zusätzlich einen zentralen Differenzenquotienten.

| Rekurrenter Gate-Koeffizient | Direkt nach dem Reiz | Unterschied früh/spät | Ableitung des Unterschieds | RMS über 67 Eingänge bei Vertauschung |
|---:|---:|---:|---:|---:|
| −6 | 0,715417 | 0,004145 | 0,002941 | 0,000716 |
| −4 | 0,715417 | 0,016893 | 0,011680 | 0,002919 |
| −2 | 0,715417 | 0,063839 | 0,039887 | 0,011030 |
| −1 | 0,715417 | 0,115293 | 0,063615 | 0,019920 |

Ein Takt pro Ereignis, Strom 0,9, Zellgedächtnis 0,3, Gate-Eingang
8 und Gate-Bias −0,5. Die Zelle startet in Ruhe und hat keinen
Grundstrom. Der letzte Wert rechnet die Vertauschung zweier solcher
Eingänge auf eine Gruppe mit 65 weiteren unveränderten Eingängen um.
Er lässt sich in beliebiger Gruppengröße \(V\) mit dem Faktor
\(\sqrt{2/V}\) aus der dritten Spalte berechnen.

Dieser lokale Effekt ist für zeitlich benachbarte sensorische Reize
und für Zeichenfolgen prüfbar. Die für spätere Entscheidungen relevante
Dynamik umfasst auch Zwischenzellen, Synapsen und Rückkopplungen.

~~~sh
cargo test --locked --release --test continuous_order -- --nocapture
~~~
