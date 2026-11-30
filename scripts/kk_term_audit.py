"""Audit of Kazakh machine-translation errors in medical terms (read-only: the dataset is not changed).

    .venv\\Scripts\\python.exe scripts\\kk_term_audit.py      # prints counts, writes results/kk_term_audit.csv

How the candidates were found: for every row, English words of the question whose Cyrillic transliteration appears
in the Kazakh question while the Russian question translated the word (no transliteration there) — e.g. "Shingles"
→ KK «Шингл…», RU «черепица» (also wrong: roof tiles). ~300 candidates were reviewed by hand; most are normal
Kazakh medical words (оптикалық, диабеттік, артериялық). The list below keeps only real errors, in three groups:
  term     — an English / Latin word left untranslated or mistranslated (meaning lost for a Kazakh reader);
  xlinked  — "X-linked" translated as «X-тәрізді» ("X-shaped"); correct: «X-тіркесті»;
  eponym   — a person's name transliterated from English spelling instead of the form used in Russian / Kazakh
             medicine (Huntington → Гентингтон); the meaning survives, but the term differs from what doctors write.
Suggested fixes are the reviewer's proposal and should be checked by a native-speaking clinician before use.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# (group, english, wrong stem in the Kazakh text, suggested Kazakh term)
FIXES = [
    ("term", "shingles", "шингл", "белдеулік теміреткі"),
    ("term", "herpes zoster", "зостер", "белдеулік теміреткі"),
    ("term", "varicella", "варикелла", "желшешек"),
    ("term", "lupus", "лупус", "қызыл жегі"),
    ("term", "diabetes insipidus", "инсипид", "қантсыз диабет"),
    ("term", "angina (pectoris)", "ангина", "стенокардия (in RU/KK «ангина» means tonsillitis)"),
    ("term", "urticaria", "уртикария", "есекжем"),
    ("term", "hives", "хивс", "есекжем"),
    ("term", "vertigo", "вертиго", "бас айналу"),
    ("term", "spina bifida", "бифида", "омыртқа жарығы"),
    ("term", "torticollis", "тортиколлис", "қисық мойын"),
    ("term", "stiff person syndrome", "стифф", "ригидті адам синдромы"),
    ("term", "muscle cramp", "крамп", "бұлшықет құрысуы"),
    ("term", "scurvy", "скурви", "цинга"),
    ("term", "shaken baby syndrome", "шакен", "сілкінген бала синдромы"),
    ("term", "athlete's foot", "атлет", "табан микозы"),
    ("term", "peeling skin", "пилинг", "терінің қабыршақтануы"),
    ("term", "absent (radius, ...)", "абсент", "болмауы / жоқтығы"),
    ("term", "herpes simplex, epidermolysis bullosa simplex", "симплекс", "қарапайым"),
    ("term", "chondrodysplasia punctata", "пунктта", "нүктелі"),
    ("term", "punctata / punctate", "пунктат", "нүктелі"),
    ("term", "osteogenesis imperfecta", "имперфект", "жетілмеген остеогенез"),
    ("term", "pemphigus / acne vulgaris", "вульгарис", "кәдімгі"),
    ("term", "lichen planus", "планус", "жалпақ теміреткі"),
    ("term", "acanthosis nigricans", "нигрикан", "қара акантоз"),
    ("term", "pseudoxanthoma elasticum", "эластикум", "эластикалық псевдоксантома"),
    ("term", "corpus callosum", "каллосум", "мидың сүйелді денесі"),
    ("term", "situs inversus", "инверсус", "ағзалардың кері орналасуы"),
    ("term", "situs inversus (variant)", "инверсис", "ағзалардың кері орналасуы"),
    ("term", "multiplex (arthrogryposis, ...)", "мультиплекс", "көптік / көптеген"),
    ("term", "dermatofibrosarcoma protuberans", "протуберан", "томпайған дерматофибросаркома"),
    ("term", "osteochondritis dissecans", "диссекан", "кесуші остеохондрит"),
    ("term", "kernicterus", "керниктерус", "ядролық сарғаю"),
    ("xlinked", "X-linked", "x-тәрізді", "X-тіркесті"),
    ("xlinked", "X-linked (Cyrillic Х)", "х-тәрізді", "Х-тіркесті"),
    ("eponym", "Huntington", "хантингтон", "Гентингтон"),
    ("eponym", "Gilbert", "гилберт", "Жильбер"),
    ("eponym", "Paget", "пагет", "Педжет"),
    ("eponym", "Ehlers-Danlos", "эхлерс", "Элерс-Данлос"),
    ("eponym", "Dandy-Walker", "уолкер", "Денди-Уокер"),
    ("eponym", "Gaucher", "гаучер", "Гоше"),
    ("eponym", "Guillain-Barre", "гилейн", "Гийен-Барре"),
    ("eponym", "Hurler", "хурлер", "Гурлер"),
    ("eponym", "Hirschsprung", "хиршспрунг", "Гиршпрунг"),
    ("eponym", "Williams", "уильямс", "Вильямс"),
    ("eponym", "Horner", "хорнер", "Горнер"),
    ("eponym", "Sandhoff", "сэндхофф", "Сандхофф"),
    ("eponym", "Fallot", "фаллот", "Фалло"),
    ("eponym", "Chagas", "чагас", "Шагас"),
    ("eponym", "Pelizaeus-Merzbacher", "пелизаеус", "Пелицеус-Мерцбахер"),
    ("eponym", "Stargardt", "старгардт", "Штаргардт"),
    ("eponym", "von Hippel-Lindau", "хиппел", "фон Гиппель-Линдау"),
    ("eponym", "Erdheim-Chester", "эрдхайм", "Эрдгейм-Честер"),
]


def main() -> None:
    from medqa.data import load_dataset

    df = load_dataset()
    q, a = df["question_kk"].str.lower(), df["answer_kk"].str.lower()
    out, groups = [], {}
    for group, en, wrong, fix in FIXES:
        mq, ma = q.str.contains(wrong, regex=False), a.str.contains(wrong, regex=False)
        rows = set(df.index[mq | ma])
        groups.setdefault(group, set()).update(rows)
        out.append({"group": group, "english": en, "wrong_kk": wrong, "suggested_kk": fix,
                    "kk_questions": int(mq.sum()), "kk_answers": int(ma.sum()), "rows": len(rows)})
    path = ROOT / "results" / "kk_term_audit.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['group']:8} {r['english'][:34]:34} {r['wrong_kk']:12} → {r['suggested_kk'][:30]:30} rows {r['rows']}")
    total = set().union(*groups.values())
    print("\nrows affected: " + ", ".join(f"{g} {len(s)}" for g, s in groups.items())
          + f", any {len(total)} of {len(df)} ({len(total) / len(df):.1%})")
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
