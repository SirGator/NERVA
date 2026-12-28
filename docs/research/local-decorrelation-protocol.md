# Pfadbildung aus lokalen Aktivitätsstatistiken ohne Antwortvorgabe

Die [Paarung](local-circuit.md) ließ die Quellen selbst entstehen,
gab dem Empfänger jedoch seine Reaktion auf jedes Beispiel vor. Diesmal
erhält ausschließlich das Rezeptorpaar externe Reize. Der Empfänger
sieht für die Plastizität neben seinen möglichen Quellen eine kleine
Gruppe örtlicher Vergleichszellen. Bei der Auswertung entfallen
Vergleich und Lernen vollständig.

## Mathematische Motivation

Bei vier gleich häufigen Kombinationen binärer Reize und Stille im
Ursprung bezeichnen a, b die beiden Einzelantworten, c die Doppelantwort,
m die mittlere Antwort und C₁, C₂ die Kovarianzen mit den Rezeptoren.
Der [Beweis in Lean](https://github.com/SirGator/NERVA_Math/blob/bf6b2cc/src/NERVA/Development/LocalDecorrelation.lean)
liefert

    a = 2m − 4C₂,    b = 2m − 4C₁,    c = 4(C₁ + C₂).

Streben die Kovarianzen gegen null und m gegen 0,5, dann ist die gesuchte
Antwort bestimmt. Ob lokale Gewichtsänderungen das erreichen, ist offen.
Mit unabhängigen Aktivierungswahrscheinlichkeiten p und q folgt aus
exakter Dekorrelation p q c = (p + q − 1) m. Bei p + q < 1 lässt sich
die Forderung mit positivem Mittel und nichtnegativer Doppelantwort
nicht erfüllen. Für andere Vergleichszellen gilt keine dieser Garantien.

## Lernregel

Wir verwenden [denselben Aufbau](local-circuit-protocol.md), dieselbe
Kontaktwahl und Betragsanpassung. Die Korrektur pro möglicher Quelle
verwendet ein vorheriges Fenster zur Schätzung einer lokalen linearen
Vorhersage der Empfängeraktivität y aus k benachbarten Signalen u.
Der Zielwert ρ = 0,5 ist für alle Reize und Zeitpunkte identisch.

    bⱼ = Cov(y, uⱼ) / (Var(uⱼ) + 0,01)
    d = ρ − Mittel(y) − (κ/k) Σ bⱼ (uⱼ − Mittel(uⱼ))
    gᵢ = Polaritätᵢ · Mittel(xᵢ d)

Alle Momente für d stammen aus dem letzten abgeschlossenen Durchgang,
bei Beginn sind sie null. Die aktuelle Quellaktivität x und die
Vergleichssignale gehen der gemessenen Antwort voraus. Die Statistik
zählt jede Darbietung einschließlich Stille. Weder der Fallindex noch
eine Zielantwort werden an das Lernen übergeben. Jedes Fenster enthält
16 Ereignisse. Gelernt wird nach dem gesamten Fenster. Jeder Kontakt
verwendet dieselben Grenzen wie zuvor. Der Vergleich dient allein der
Plastizität. In der Testphase entscheidet nur der unveränderte Graph.

Zwei getrennte Versuche prüfen als Vergleich die beiden Rezeptoren
(zwei Schritte zuvor) oder die ersten acht zufälligen Zwischenzellen
(einen Schritt zuvor). Letzteres prüft, ob die bisherige Reizaufteilung
auch ohne Zugriff auf die Rezeptorkanäle gelingt. Mittlere Aktivität
und Dekorrelation sind gewählte Lernziele, keine allgemeine Herleitung
von Bedeutung aus beliebigen Daten.

## Vorab festgelegte Auswertung

Je Versuch nutzen wir für die Auswahl 15401 bis 15410, ausgeglichene
Fälle, κ aus {1, 2, 4, 8}, η aus {0,02, 0,05, 0,1} und 32, 128 oder 512
Durchgänge. Reihenfolge der Kriterien wie im vorigen Versuch, bei
weiterem Gleichstand kleineres κ. Erst ab 8/10 vollständig richtigen
Graphen prüfen wir die gewählte Kombination für diese Vergleichsgruppe
bei 15411 bis 15450. Die unabhängige Einheit bleibt der Graph. Es
gelten dieselben 484 Eingabepaare und dieselbe feste Schwelle von 0,5.

Für eine Bestätigung verlangen wir mindestens 32/40 vollständig richtige
Graphen, Ausfall aller vollständigen Lösungen bei getrenntem Blockieren
der letzten erregenden oder hemmenden Pfade, eine identische Rückkehr
nach Freigabe und mindestens acht vollständige Graphen Vorsprung vor
reiner Mittelwertregulation (κ = 0). Zusätzlich prüfen wir den
Nullsollwert, zufällig gewählte Quellen bei identischem Polaritätsverlauf,
dieselben Zufallsquellen ab Beginn sowie die Übungsfolgen mit p = q = 0,25
und p = q = 0,75. Die beiden veränderten Häufigkeiten prüfen wir mit
denselben gewählten Einstellungen und derselben Zahl von Reizen.
Sie beeinflussen die Auswahl und das Erfolgskriterium nicht.
