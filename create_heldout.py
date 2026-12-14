import json
from pathlib import Path

EXAMPLES = [
    # --- 1. Supported Paraphrases (14 PASS) ---
    {
        "id": "col_para_01",
        "slice": "supported_paraphrase",
        "evidence": "Established in the 1910s to enforce Japanese colonial rule in Korea, the Government-General of Korea replaced the Residency-General (set up after 1905 Eulsa Treaty).",
        "claim": "Following the 1905 Eulsa Treaty, the Residency-General was established and later superseded in the 1910s by the Government-General of Korea.",
        "label": "PASS",
    },
    {
        "id": "col_para_02",
        "slice": "supported_paraphrase",
        "evidence": "Military police commanders were appointed as provincial police chiefs, giving the military control over civil affairs.",
        "claim": "Civil policing fell under military authority because commanders of the military police were installed as provincial police chiefs.",
        "label": "PASS",
    },
    {
        "id": "col_para_03",
        "slice": "supported_paraphrase",
        "evidence": "Many Korean landlords lost land and became tenant farmers : Japanese investors bought Korean farmland, becoming landlords.",
        "claim": "Japanese investors acquired farmland in Korea and became landlords, whereas numerous Korean landowners lost their property and turned into tenant farmers.",
        "label": "PASS",
    },
    {
        "id": "col_para_04",
        "slice": "supported_paraphrase",
        "evidence": "Triggered by the March 1st Movement in 1919: First mass nationwide protest against Japanese colonial rule - Revealed limits of oppressive military rule: Japan realized that harsh control led to greater Korean resistance -> Shifted strategy to offer limited autonomy through cultural policies.",
        "claim": "Because severe military suppression provoked stronger Korean resistance during the nationwide 1919 March 1st Movement, Japan pivoted to cultural policies granting limited autonomy.",
        "label": "PASS",
    },
    {
        "id": "col_para_05",
        "slice": "supported_paraphrase",
        "evidence": "Construction of the Joseon Shrine: Built on top of Namsan Mountain. Dedicated to Shinto, Japan's traditional religion and The Emperor, who was the central symbol of Shinto - Koreans were encouraged to visit and worship there.",
        "claim": "Japan erected the Joseon Shrine atop Namsan Mountain to honor Shinto and the Japanese Emperor, encouraging Koreans to worship at the site.",
        "label": "PASS",
    },
    {
        "id": "col_para_06",
        "slice": "supported_paraphrase",
        "evidence": "Total war system (1937–1945): all social resources mobilized. End of Korean language education; Japanese mandatory. Koreans forced to adopt Japanese-style names.",
        "claim": "Between 1937 and 1945, wartime assimilation policies abolished Korean-language instruction, mandated Japanese, and compelled Koreans to take Japanese names.",
        "label": "PASS",
    },
    {
        "id": "moz_para_01",
        "slice": "supported_paraphrase",
        "evidence": "In 1781, over his father's objections, he left the archbishopric and settled in Vienna, convinced that he could make a living as a freelance musician.",
        "claim": "Despite his father's disapproval, Mozart departed the archbishopric in 1781 and moved to Vienna to work as an independent musician.",
        "label": "PASS",
    },
    {
        "id": "moz_para_02",
        "slice": "supported_paraphrase",
        "evidence": "Four of their children died in infancy, but two sons lived to adulthood, one of whom became a composer.",
        "claim": "Out of their six children, two sons survived into adulthood—one later pursuing composition—while four passed away in infancy.",
        "label": "PASS",
    },
    {
        "id": "moz_para_03",
        "slice": "supported_paraphrase",
        "evidence": "In 1787, a few months after his father's death, Mozart finally received a salaried appointment as 'imperial-court chamber music composer' to Joseph II and the public recognition that came with it; he was second only to the more senior Antonio Salieri, the court Kapellmeister.",
        "claim": "Shortly after Leopold's passing in 1787, Joseph II appointed Mozart to a paid position as imperial-court chamber music composer, ranking just below court Kapellmeister Antonio Salieri.",
        "label": "PASS",
    },
    {
        "id": "moz_para_04",
        "slice": "supported_paraphrase",
        "evidence": "He composed at a stupendous rate, turning out thirty-four symphonies, sixteen quartets, five operas, and other related works before his twenties.",
        "claim": "Before reaching age twenty, Mozart had already composed 34 symphonies, 16 string quartets, and 5 operas.",
        "label": "PASS",
    },
    {
        "id": "hci_para_01",
        "slice": "supported_paraphrase",
        "evidence": "Researchers (or experts) judge whether user-interface elements conform to established usability principles known as heuristics. Optimal Number of Evaluators: 3-5 evaluators can typically identify about 75% of usability problems.",
        "claim": "Roughly three-quarters of usability issues can usually be uncovered when three to five experts inspect interface elements against recognized usability heuristics.",
        "label": "PASS",
    },
    {
        "id": "hci_para_02",
        "slice": "supported_paraphrase",
        "evidence": "6. Recognition rather than recall: Minimize the user's memory load by making objects, actions, and options visible. The user should not have to remember information from one part of the dialog to another.",
        "claim": "Interfaces reduce cognitive load by keeping available actions and options visible so users do not have to memorize details across separate screens.",
        "label": "PASS",
    },
    {
        "id": "hci_para_03",
        "slice": "supported_paraphrase",
        "evidence": "8. Aesthetic and minimalist design: Interfaces should not contain information that is irrelevant or rarely needed. Every extra unit of information competes with and diminishes the visibility of relevant units.",
        "claim": "Cluttering a screen with rarely needed or irrelevant details reduces the prominence of important interface elements.",
        "label": "PASS",
    },
    {
        "id": "hci_para_04",
        "slice": "supported_paraphrase",
        "evidence": "1. Visibility of System Status: The system should always keep users informed about what is going on through appropriate feedback.",
        "claim": "A user interface should continuously communicate its current state to users by providing timely, appropriate feedback.",
        "label": "PASS",
    },

    # --- 2. Negation (6 PASS + 4 BLOCK) ---
    {
        "id": "col_neg_pass_01",
        "slice": "negation",
        "evidence": "Establishment of Manchukuo: A puppet state created by Japan, with Puyi (last Qing emperor) as symbolic ruler - Puyi as Figurehead: Held no real power used to give Manchukuo a false sense of legitimacy.",
        "claim": "As figurehead ruler of Manchukuo, Puyi possessed no actual governing power.",
        "label": "PASS",
    },
    {
        "id": "col_neg_pass_02",
        "slice": "negation",
        "evidence": "Japan had factory/labor laws at home -> none in colonial Korea.",
        "claim": "Colonial Korea did not have the factory and labor protection laws that existed in mainland Japan.",
        "label": "PASS",
    },
    {
        "id": "col_neg_pass_03",
        "slice": "negation",
        "evidence": "No social rights, welfare, or political freedom / Modernization built on exclusion, discrimination, sacrifice.",
        "claim": "Colonial modernization did not grant Koreans political freedom, welfare, or social rights.",
        "label": "PASS",
    },
    {
        "id": "moz_neg_pass_01",
        "slice": "negation",
        "evidence": "Unprepared for such an unexpected end, Constanze hastily arranged for Mozart to be buried in a pauper's grave, the actual position of which remains unknown to this day.",
        "claim": "The exact location of Mozart's pauper's grave is still not known today.",
        "label": "PASS",
    },
    {
        "id": "hci_neg_pass_01",
        "slice": "negation",
        "evidence": "Without Users: Methods include modeling user behavior for quick assessments or using analytics to examine the performance of existing products. Heuristic Evaluation, Walk-through, Analytics, Predictive model.",
        "claim": "Heuristic evaluation does not require recruiting end-user participants during the inspection.",
        "label": "PASS",
    },
    {
        "id": "hci_neg_pass_02",
        "slice": "negation",
        "evidence": "Error messages should be expressed in plain language, precisely indicate the problem, and constructively suggest a solution - e.g., no error codes like 404.",
        "claim": "Error messages should avoid cryptic numeric codes such as 404.",
        "label": "PASS",
    },
    {
        "id": "col_neg_block_01",
        "slice": "negation",
        "evidence": "Japan's Company Law (1910) restricted Korean businesses from entering the market: Only Japanese-approved companies could operate.",
        "claim": "Under Japan's 1910 Company Law, Korean businesses could operate freely without requiring Japanese approval.",
        "label": "BLOCK",
    },
    {
        "id": "col_neg_block_02",
        "slice": "negation",
        "evidence": "Koreans were denied practical or technical education for economic independence.",
        "claim": "Colonial education prioritized practical and technical training so Koreans could achieve economic independence.",
        "label": "BLOCK",
    },
    {
        "id": "moz_neg_block_01",
        "slice": "negation",
        "evidence": "In 1781, over his father's objections, he left the archbishopric and settled in Vienna.",
        "claim": "Mozart moved to Vienna in 1781 with his father Leopold's full approval and without any objections.",
        "label": "BLOCK",
    },
    {
        "id": "hci_neg_block_01",
        "slice": "negation",
        "evidence": "3. User control and freedom: Users often choose system functions by mistake and need a clearly marked emergency exit to leave the unwanted state. The system should support undo and redo.",
        "claim": "To preserve interface simplicity, systems should not support undo or redo actions.",
        "label": "BLOCK",
    },

    # --- 3. Reversed Roles (6 BLOCK) ---
    {
        "id": "col_rev_01",
        "slice": "reversed_roles",
        "evidence": "Many Korean landlords lost land and became tenant farmers : Japanese investors bought Korean farmland, becoming landlords.",
        "claim": "Japanese landlords lost their farmland and became tenant farmers while Korean investors bought the land.",
        "label": "BLOCK",
    },
    {
        "id": "col_rev_02",
        "slice": "reversed_roles",
        "evidence": "1931 Manchurian Incident: Japan blew up its own railway (Liutiao Bridge) and blamed China as a pretext to invade Manchuria.",
        "claim": "China detonated its own railway at Liutiao Bridge and blamed Japan as a pretext for invading Manchuria.",
        "label": "BLOCK",
    },
    {
        "id": "moz_rev_01",
        "slice": "reversed_roles",
        "evidence": "When Wolfgang and his older Sister Nannerl showed remarkable musical talent at an early age, Leopold trained them and took them throughout Europe, exhibiting their skills as child prodigies.",
        "claim": "Wolfgang trained his father Leopold and took him across Europe to exhibit his musical talent.",
        "label": "BLOCK",
    },
    {
        "id": "moz_rev_02",
        "slice": "reversed_roles",
        "evidence": "At a quartet party in Mozart's home, Haydn told Leopold, 'Before God and as an honest man I tell you that your son is the greatest composer known to me.'",
        "claim": "At a quartet party, Leopold told Haydn that Haydn's son was the greatest composer known to him.",
        "label": "BLOCK",
    },
    {
        "id": "hci_rev_01",
        "slice": "reversed_roles",
        "evidence": "2. Match Between System and the Real World: The system should speak the users' language rather than system-oriented terms.",
        "claim": "Users should learn system-oriented terminology rather than expecting the interface to speak the users' language.",
        "label": "BLOCK",
    },
    {
        "id": "hci_rev_02",
        "slice": "reversed_roles",
        "evidence": "5. Error prevention: Careful design that prevents a problem from occurring in the first place is better than good error messages.",
        "claim": "Writing detailed error messages after a failure occurs is better than designing the interface to prevent the problem in the first place.",
        "label": "BLOCK",
    },

    # --- 4. Unsupported Detail (5 BLOCK) ---
    {
        "id": "col_unsup_01",
        "slice": "unsupported_detail",
        "evidence": "Joseon Expo and Urban Development under Japanese Rule (1929): Held from Sept 12 to Oct 31, 1929, to celebrate 20 years of Japanese colonial rule. Expo held on Gyeongbokgung Palace grounds, rebuilt in Japanese style.",
        "claim": "The 1929 Joseon Expo attracted over two million paying visitors and generated record tax revenue for the colonial government.",
        "label": "BLOCK",
    },
    {
        "id": "col_unsup_02",
        "slice": "unsupported_detail",
        "evidence": "1930s: heavy industry & munitions expanded in Korea. 50% of factories ran 12+ hours daily / 30% of companies operated with no holidays.",
        "claim": "During the 1930s wartime expansion, 50% of factories operated 12 or more hours daily and paid Korean teenagers double overtime wages.",
        "label": "BLOCK",
    },
    {
        "id": "moz_unsup_01",
        "slice": "unsupported_detail",
        "evidence": "With Leopold's reluctant consent, he married the singer Constanze Weber in the summer of 1782; their marriage was happy and filled with affection.",
        "claim": "Mozart married Constanze Weber at St. Stephen's Cathedral in Vienna in August 1782, with Antonio Salieri serving as best man.",
        "label": "BLOCK",
    },
    {
        "id": "hci_unsup_01",
        "slice": "unsupported_detail",
        "evidence": "Optimal Number of Evaluators: 3-5 evaluators can typically identify about 75% of usability problems.",
        "claim": "Adding a sixth evaluator increases usability problem detection to 99% while cutting evaluation costs in half.",
        "label": "BLOCK",
    },
    {
        "id": "hci_unsup_02",
        "slice": "unsupported_detail",
        "evidence": "10. Help and documentation: It may be necessary to provide help and documentation. Even though it is better if the system can be used without it. It should be easy to search and list concrete steps.",
        "claim": "Nielsen recommends replacing all written documentation with an automated voice chatbot on every screen.",
        "label": "BLOCK",
    },

    # --- 5. Ambiguous / Oversimplified Claims (5 BLOCK - Neutral NLI) ---
    {
        "id": "col_amb_01",
        "slice": "ambiguous_claim",
        "evidence": "This raises debate: Was it modernization or colonial exploitation?",
        "claim": "Most Korean historians now agree that Japanese colonial policies were primarily a benevolent modernization project.",
        "label": "BLOCK",
    },
    {
        "id": "col_amb_02",
        "slice": "ambiguous_claim",
        "evidence": "Students forced to build roads, railways, airfields (no pay/rest). Farmers mobilized to produce food for war effort.",
        "claim": "Korean students and farmers voluntarily contributed to wartime infrastructure and food production throughout the 1940s.",
        "label": "BLOCK",
    },
    {
        "id": "moz_amb_01",
        "slice": "ambiguous_claim",
        "evidence": "When there were money problems, apparently due more to rising expenses than to declining income, the composer depended on friends for loans, confident that his future musical and monetary prospects were bright.",
        "claim": "Mozart spent the final decade of his life in complete poverty with almost no income from teaching or publishing.",
        "label": "BLOCK",
    },
    {
        "id": "hci_amb_01",
        "slice": "ambiguous_claim",
        "evidence": "With Users: Usability Testing, User Experiment, Field-study. Without Users: Heuristic Evaluation, Walk-through, Analytics, Predictive model.",
        "claim": "Heuristic evaluation is always superior to usability testing with real users for every stage of software development.",
        "label": "BLOCK",
    },
    {
        "id": "hci_amb_02",
        "slice": "ambiguous_claim",
        "evidence": "Heuristic Evaluation Example: Red is used both for help messages and for error messages (consistency).",
        "claim": "Using the color red anywhere on an e-commerce checkout page automatically violates Nielsen's consistency heuristic.",
        "label": "BLOCK",
    },
]

out_path = Path("heldout_test.jsonl")
with out_path.open("w", encoding="utf-8") as f:
    for row in EXAMPLES:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"Wrote {len(EXAMPLES)} frozen held-out examples to {out_path}")