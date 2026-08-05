#decision

Aus „Richtlinien für die formale Gestaltung von Bachelorarbeiten", FB Wirtschaftswissenschaften Uni Konstanz, **Juni 2017** (`pdfs/Leitfaden_wissenschaftliches_Schreiben_2017.pdf`). Abgabemodalitäten und Fristen in [[abgabe formalia]].

> **Vorbemerkung des Leitfadens:** einzelne Prüfer setzen *zusätzliche* formale Regeln. Mit Brüggemann abklären, ob es welche gibt.

## Umfang — die offene Frage ist beantwortet

Richtwert **20 Seiten** (Wirtschaftswissenschaften). **„Quellenverzeichnis, Tabellen, Abbildungen, etc. werden hierbei nicht mitgezählt."**

→ Die MSFE-Tabellen, Heatmaps und Bootstrap-p-Wert-Tabellen kosten kein Seitenbudget. 20 Seiten sind reiner Fließtext. Das entschärft den Konflikt univariat + VAR deutlich.

## Seitenlayout

| | |
|---|---|
| Format | DIN A4, **einseitig**, **Blocksatz**, einheitliche Papierqualität |
| Rand oben / unten | 2 cm (gilt nicht für Seitenzahlen) |
| Rand links | **4 cm** |
| Rand rechts | 2 cm |
| Schrift | **Times New Roman 13 pt** *oder* **Arial 12 pt** |
| Zeilenabstand | **1,5** |
| Fußnoten | gleiche Schriftart, **1 pt kleiner**; 1,5 Zeilen zwischen Fußnoten, 1 Zeile innerhalb |
| Seitenzahlen | einheitlich, zentriert oder rechtsbündig, Kopf- oder Fußzeile |

LaTeX-Hinweis: 13 pt gibt es in Standardklassen nicht (nur 10/11/12) → `extarticle`/`extsizes` oder manuell setzen. Alternativ Arial 12 pt wählen, das ist einfacher (`helvet`, aber Times passt besser zum Fach — dann 13 pt lösen).

## Aufbau und Nummerierung

1. **Vorsatz** — leeres weißes Blatt (ohne Nummerierung)
2. **Titelblatt** (ohne Nummerierung) — Muster siehe unten
3. evtl. Vorwort / Inhaltsverzeichnis / Abbildungs- / Tabellen- / Abkürzungsverzeichnis → **römisch klein**
4. **Text** → **arabisch**
5. **Literaturverzeichnis** → arabisch (Zählung läuft durch)
6. evtl. **Anhang** → arabisch
7. **Vorsatz** — leeres weißes Blatt (ohne Nummerierung)

Seiten*zählung* beginnt beim Titelblatt, Seiten*nummerierung* erst auf der Folgeseite — die erste sichtbare Zahl ist also **„ii"**.

Gliederungsregeln: fortlaufend arabisch, **kein Punkt hinter der letzten Zahl** (3.2, nicht 3.2.), **nie nur ein Unterpunkt** (wenn 3.1, dann auch 3.2), **max. drei Ebenen**. Überschriften linksbündig, Seitenzahl rechtsbündig, exakter Wortlaut ins Inhaltsverzeichnis. Verzeichnisse bekommen keine Kapitelnummer.

## Tabellen, Abbildungen, Formeln

- fortlaufend nummeriert, **Untertitel**, **Quellenbeleg** — auch bei eigenen Berechnungen
- verständnisrelevante Tabellen in den Text; **„ganz unförmige" dürfen in den Anhang**, auch wenn sie fürs Verständnis nötig sind → deckt die großen MSFE-Panels ab
- Formeln: **zentriert**, durch Leerzeilen abgesetzt, **Nummerierung rechtsbündig am Rand**; jedes Symbol bei Erstverwendung definieren, **einheitliche Notation über die ganze Arbeit** (deckt sich mit dem Roadmap-Punkt zur konsistenten Notation); optional Symbolverzeichnis
- Abkürzungen sparsam; fachübliche brauchen keine Erklärung

## Anhang

Vorgesehen für „Rohdaten, Datenauswertungen, längere mathematische Zwischenschritte" → passt für die vollständigen MSFE-Tabellen, Bootstrap-Details und ggf. Code-Auszüge.

## Zitieren

- Autor-Jahr im Text: `Marcellino et al. (2006)` bzw. `(Marcellino et al. 2006, S. 120)`; ab drei Autoren „et al." zulässig
- gleiches Jahr desselben Autors → 1984a / 1984b
- Literaturverzeichnis alphabetisch nach Nachname, bei mehreren Werken chronologisch; **nur zitierte Quellen**
- Stil nach fachüblichem Standard — **für VWL: AER oder Elsevier**. MSW erschien im *Journal of Econometrics* (Elsevier) → Elsevier-Stil ist die naheliegende Wahl.
- aktuellste Version zitieren (Journal- statt Working-Paper-Version)
- Sekundärzitate nur wenn Original nicht einsehbar, dann „zitiert nach …"

## Titelblatt (Muster Anhang 1)

```
                          Titel

              Wissenschaftliche Arbeit
            Zur Erlangung des Grades eines
                 Bachelor of Science
        Im Fachbereich Wirtschaftswissenschaften
            der Universität Konstanz

Verfasser:            Florian Metz
                      <Adresse>
Bearbeitungszeitraum: 03.08.2026 – 31.08.2026
Gutachter:            Prof. Dr. Ralf Brüggemann

Konstanz, den <Datum>
```

Titel **exakt** wie im Bescheid — siehe [[abgabe formalia]].

## Konflikte mit dem Bescheid — Bescheid gilt

- **Exemplare:** Leitfaden sagt „zwei Exemplare", Bescheid vom 28.07.2026 sagt „in einfacher … Ausgabe". Der Bescheid ist neuer und individuell adressiert → **ein** Exemplar. Bei Abgabe ggf. kurz rückfragen.
- **Sprache:** Leitfaden erlaubt Deutsch oder Englisch, Bescheid legt **Englisch** fest.

## Bindung — Leitfaden ist präziser als die Webseite

„Ringbuchbindungen sind nicht zulässig. Empfohlen wird eine **Kaltleim-Klebebindung mit weichem Karton und Rückenband**."

→ **Kaltleim, nicht Hotmelt.** Bei Copy Service Biersack heißt das: über Nacht oder 4 h mit Termin, nicht die 1–2-h-Express-Variante. Terminplanung in [[abgabe formalia]] entsprechend.

Vorne und hinten je ein leeres Blatt **mit einbinden**.

## Bibliotheksveröffentlichung

Auf Blatt 3 wird abgefragt, ob die UB die Arbeit katalogisieren und öffentlich zugänglich machen darf. **Der Fachbereich empfiehlt ausdrücklich, dem nicht zuzustimmen** — man könne später immer noch eine überarbeitete Version veröffentlichen. Freie Entscheidung, aber die Hausempfehlung ist „nein".

## Weiterführend

E-Learning-Modul des Fachbereichs auf ILIAS: `https://ilias.uni-konstanz.de/ilias/goto.php?target=crs_423297`
