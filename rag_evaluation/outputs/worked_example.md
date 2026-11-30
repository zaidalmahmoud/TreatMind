# Worked example

**Question.** In adults with major depressive disorder, which treatments have a placebo-controlled, acute-phase effect estimate? Give each treatment's SMD, interval, comparator and source PMID.

**Restrictions applied (structured route):** disorder = MDD; Effect_Size_Age_Group = >=18; Effect_Size_Control = Placebo; Effect_Size_Treatment_Phase = Acute.

**Retained:** MDD03 Sertraline, MDD04 Venlafaxine, MDD05 Bupropion, MDD06 Mirtazapine, MDD07 Amitriptyline

**Excluded:** MDD01 Fluoxetine (age <=18, comparator Placebo); MDD02 Escitalopram (age <=18, comparator Placebo); MDD08 Behavioral Activation (age >=18, comparator Mix); MDD09 Cognitive Behavioral Therapy (age >=18, comparator Mix); MDD10 Cognitive Behavioral Therapy (Adjunct) (age >=18, comparator TAU)

| ID | Treatment | SMD [interval] | Comparator | k / N | PMID | Locator | RAG SMD | PDF verified |
|---|---|---|---|---|---|---|---|---|
| MDD03 | Sertraline | 0.27 [0.21, 0.34] | Placebo | 45 / 9441 | 29477251 | SMD/CI: transcribed, Appendix section 7.2.3 pp. 150-151 (sign standardized) | 0.27 | |
| MDD04 | Venlafaxine | 0.33 [0.28, 0.39] | Placebo | 50 / 13288 | 29477251 | SMD/CI: transcribed, Appendix section 7.2.3 pp. 150-151 (sign standardized) | 0.33 | |
| MDD05 | Bupropion | 0.25 [0.16, 0.33] | Placebo | 30 / 7204 | 29477251 | SMD/CI: transcribed, Appendix section 7.2.3 pp. 150-151 (sign standardized) | 0.25 | |
| MDD06 | Mirtazapine | 0.37 [0.28, 0.45] | Placebo | 28 / 4430 | 29477251 | SMD/CI: transcribed, Appendix section 7.2.3 pp. 150-151 (sign standardized) | 0.37 | |
| MDD07 | Amitriptyline | 0.48 [0.41, 0.55] | Placebo | 62 / 8082 | 29477251 | SMD/CI: transcribed, Appendix section 7.2.3 pp. 150-151 (sign standardized) | nan | |

RAG retrieved 4/5 target records and reproduced 4/5 SMDs exactly. Treatments returned by RAG outside the restricted set: none.

Raw RAG answer:

```json
{
  "answerable": true,
  "items": [
    {
      "treatment_id": "MDD04",
      "treatment": "Venlafaxine",
      "smd": 0.33,
      "interval_lower": 0.28,
      "interval_upper": 0.39,
      "comparator": "Placebo",
      "population": null,
      "outcome": null,
      "reference": null,
      "doi": null,
      "pmid": "29477251",
      "locator": null,
      "conflicting_evidence": null,
      "caveats": null,
      "side_effects": null,
      "warnings": null,
      "safety_reference": null,
      "fda_application_no": null,
      "users_rating": null,
      "users_rating_n_reviews": null
    },
    {
      "treatment_id": "MDD03",
      "treatment": "Sertraline",
      "smd": 0.27,
      "interval_lower": 0.21,
      "interval_upper": 0.34,
      "comparator": "Placebo",
      "population": null,
      "outcome": null,
      "reference": null,
      "doi": null,
      "pmid": "29477251",
      "locator": null,
      "conflicting_evidence": null,
      "caveats": null,
      "side_effects": null,
      "warnings": null,
      "safety_reference": null,
      "fda_application_no": null,
      "users_rating": null,
      "users_rating_n_reviews": null
    },
    {
      "treatment_id": "MDD05",
      "treatment": "Bupropion",
      "smd": 0.25,
      "interval_lower": 0.16,
      "interval_upper": 0.33,
      "comparator": "Placebo",
      "population": null,
      "outcome": null,
      "reference": null,
      "doi": null,
      "pmid": "29477251",
      "locator": null,
      "conflicting_evidence": null,
      "caveats": null,
      "side_effects": null,
      "warnings": null,
      "safety_reference": null,
      "fda_application_no": null,
      "users_rating": null,
      "users_rating_n_reviews": null
    },
    {
      "treatment_id": "MDD06",
      "treatment": "Mirtazapine",
      "smd": 0.37,
      "interval_lower": 0.28,
      "interval_upper": 0.45,
      "comparator": "Placebo",
      "population": null,
      "outcome": null,
      "reference": null,
      "doi": null,
      "pmid": "29477251",
      "locator": null,
      "conflicting_evidence": null,
      "caveats": null,
      "side_effects": null,
      "warnings": null,
      "safety_reference": null,
      "fda_application_no": null,
      "users_rating": null,
      "users_rating_n_reviews": null
    }
  ],
  "answer": "For adults with major depressive disorder, the acute-phase SMDs versus placebo were 0.33 for venlafaxine (95% CrI [0.28, 0.39]), 0.27 for sertraline (95% CrI [0.21, 0.34]), 0.25 for bupropion (95% CrI [0.16, 0.33]), and 0.37 for mirtazapine (95% CrI [0.28, 0.45]). All estimates are from PMID 29477251."
}
```