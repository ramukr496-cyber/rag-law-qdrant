"""Small fallback corpus (plain-language summaries) so the app is usable before
you ingest the full Constitution/BNS PDF. These are simplified summaries for
demonstration — NOT verbatim law and NOT legal advice. Replace by ingesting the
official PDF with ingest_pdf.py.
"""

SAMPLE_DOCS = [
    {
        "title": "Constitution of India (summary)",
        "section": "Right to Equality — Article 14",
        "text": (
            "Article 14 guarantees that the State shall not deny to any person "
            "equality before the law or the equal protection of the laws within "
            "the territory of India. In plain terms, everyone is treated equally "
            "under the law, and the State may make reasonable classifications so "
            "long as they are based on a real distinction and relate to a "
            "legitimate objective."
        ),
    },
    {
        "title": "Constitution of India (summary)",
        "section": "Right to Freedom — Article 19",
        "text": (
            "Article 19 protects several freedoms of citizens, including freedom "
            "of speech and expression, to assemble peaceably, to form "
            "associations, to move freely throughout India, to reside anywhere, "
            "and to practise any profession. These freedoms are not absolute: the "
            "State may impose reasonable restrictions on grounds such as public "
            "order, security of the State, decency, or morality."
        ),
    },
    {
        "title": "Constitution of India (summary)",
        "section": "Protection of Life and Liberty — Article 21",
        "text": (
            "Article 21 provides that no person shall be deprived of their life "
            "or personal liberty except according to procedure established by "
            "law. Courts have read this broadly to include rights such as the "
            "right to live with dignity, to privacy, and to a fair procedure."
        ),
    },
    {
        "title": "Constitution of India (summary)",
        "section": "Directive Principles — Part IV",
        "text": (
            "The Directive Principles of State Policy set goals for governance — "
            "such as securing a social order for the welfare of the people, equal "
            "pay, and free legal aid. Unlike Fundamental Rights they are not "
            "directly enforceable in court, but they are fundamental to the "
            "governance of the country and the State should apply them in making "
            "laws."
        ),
    },
    {
        "title": "Bharatiya Nyaya Sanhita, 2023 (summary)",
        "section": "Overview",
        "text": (
            "The Bharatiya Nyaya Sanhita, 2023 (BNS) is the criminal code of "
            "India that replaced the Indian Penal Code, 1860. It defines offences "
            "and prescribes punishments, reorganising and updating the earlier "
            "provisions. Along with the Bharatiya Nagarik Suraksha Sanhita and the "
            "Bharatiya Sakshya Adhiniyam, it forms the updated framework of "
            "Indian criminal law."
        ),
    },
    {
        "title": "Bharatiya Nyaya Sanhita, 2023 (summary)",
        "section": "General principles of criminal liability",
        "text": (
            "Criminal liability generally requires both a prohibited act and, for "
            "most offences, a guilty state of mind (intention or knowledge). The "
            "code recognises general exceptions — for example acts done by a "
            "person incapable of judgement, or in private defence — under which "
            "conduct that would otherwise be an offence is not punishable."
        ),
    },
]
