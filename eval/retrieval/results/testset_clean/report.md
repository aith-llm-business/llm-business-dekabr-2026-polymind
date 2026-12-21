# Retrieval eval: testset_clean.jsonl

Run 2026-12-21T12:42:39+00:00, commit `adc7375183d53c94a7a60b950d83a9848aa27fc8-dirty`, 43 questions (37 answerable), KB 50 chunks, threshold 0.4, K=5.

## Ranking (answerable questions; pass@5 = all expected chunks within the agent's top-5)

| mode | pass@5 | pass (testset rule) | hit@1 | recall@5 | MRR@10 |
|---|---|---|---|---|---|
| hybrid | 0.892 (33/37, CI95 0.75–0.96) | 0.892 | 0.892 | 0.892 | 0.892 |
| hybrid_no_cut | 1.000 (37/37, CI95 0.91–1.00) | 1.000 | 0.973 | 1.000 | 0.986 |
| dense | 1.000 (37/37, CI95 0.91–1.00) | 1.000 | 0.946 | 1.000 | 0.973 |
| bm25 | 0.973 (36/37, CI95 0.86–0.99) | 0.892 | 0.838 | 0.973 | 0.900 |

## Paired comparison with the component (same questions)

| pair | n | pass@5: only base / only other | sign test p | MRR diff | randomization p |
|---|---|---|---|---|---|
| hybrid vs hybrid_no_cut | 37 | 0 / 4 | 0.125 | -0.095 | 0.1239 |
| hybrid vs dense | 37 | 0 / 4 | 0.125 | -0.081 | 0.2496 |
| hybrid vs bm25 | 37 | 0 / 3 | 0.25 | -0.008 | 0.9598 |

## pass@5 by category (hybrid)

| category | pass@5 |
|---|---|
| colloquial | 0.571 (4/7, CI95 0.25–0.84) |
| direct | 0.955 (21/22, CI95 0.78–0.99) |
| multi | 1.000 (8/8, CI95 0.68–1.00) |

## Refusal (empty result or max dense cosine in top-5 below threshold)

| mode | correct refusal | false refusal | end-to-end pass | AUROC max score | AUROC gap |
|---|---|---|---|---|---|
| hybrid | 0.667 (4/6, CI95 0.30–0.90) | 0.108 (4/37, CI95 0.04–0.25) | 0.860 (37/43, CI95 0.73–0.93) | 0.919 | 0.833 |
| hybrid_no_cut | 0.667 (4/6, CI95 0.30–0.90) | 0.108 (4/37, CI95 0.04–0.25) | 0.860 (37/43, CI95 0.73–0.93) | 0.955 | 0.793 |
| dense | 0.667 (4/6, CI95 0.30–0.90) | 0.108 (4/37, CI95 0.04–0.25) | 0.860 (37/43, CI95 0.73–0.93) | 0.955 | 0.761 |

Refused by category (hybrid):

| category | refused |
|---|---|
| needs_clarification | 0/1 |
| no_answer_catalog | 1/1 |
| no_answer_instruction | 1/1 |
| no_answer_order | 1/2 |
| no_answer_other_topic | 1/1 |

Threshold sweep, cell = correct refusals · false refusals · end-to-end pass:

| threshold | hybrid | hybrid_no_cut | dense |
|---|---|---|---|
| 0.20 | 4/6 · 4/37 · 37/43 | 3/6 · 0/37 · 40/43 | 3/6 · 0/37 · 40/43 |
| 0.25 | 4/6 · 4/37 · 37/43 | 3/6 · 0/37 · 40/43 | 3/6 · 0/37 · 40/43 |
| 0.30 | 4/6 · 4/37 · 37/43 | 3/6 · 0/37 · 40/43 | 3/6 · 0/37 · 40/43 |
| 0.35 | 4/6 · 4/37 · 37/43 | 3/6 · 0/37 · 40/43 | 3/6 · 0/37 · 40/43 |
| 0.40 | 4/6 · 4/37 · 37/43 | 4/6 · 4/37 · 37/43 | 4/6 · 4/37 · 37/43 |
| 0.45 | 6/6 · 6/37 · 37/43 | 6/6 · 6/37 · 37/43 | 6/6 · 6/37 · 37/43 |
| 0.50 | 6/6 · 9/37 · 34/43 | 6/6 · 9/37 · 34/43 | 6/6 · 9/37 · 34/43 |
| 0.55 | 6/6 · 15/37 · 28/43 | 6/6 · 15/37 · 28/43 | 6/6 · 15/37 · 28/43 |
| 0.60 | 6/6 · 23/37 · 20/43 | 6/6 · 23/37 · 20/43 | 6/6 · 23/37 · 20/43 |
| 0.65 | 6/6 · 30/37 · 13/43 | 6/6 · 30/37 · 13/43 | 6/6 · 30/37 · 13/43 |
| 0.70 | 6/6 · 34/37 · 9/43 | 6/6 · 34/37 · 9/43 | 6/6 · 34/37 · 9/43 |
| 0.75 | 6/6 · 37/37 · 6/43 | 6/6 · 37/37 · 6/43 | 6/6 · 37/37 · 6/43 |
| 0.80 | 6/6 · 37/37 · 6/43 | 6/6 · 37/37 · 6/43 | 6/6 · 37/37 · 6/43 |

## Failures (hybrid): 6

- `cp2-08` [direct] gold ranks {'non-returnable': None}, refused=True
  - Можно вернуть вскрытую косметику, если с ней всё в порядке?
  - top-5: empty
- `cp2-18` [colloquial] gold ranks {'pickup-other-person': None}, refused=True
  - За покупкой вместо меня зайдёт знакомый. Что ему нужно назвать на выдаче?
  - top-5: empty
- `cp2-20` [colloquial] gold ranks {'support-first-line-limits': None}, refused=True
  - Чат поддержки сам согласует возврат 3500 рублей или надо передавать старшему?
  - top-5: empty
- `cp2-23` [colloquial] gold ranks {'wrong-item': None}, refused=True
  - Заказывал синий свитер, а прислали красный. Как это оформить и кто оплачивает обратную доставку?
  - top-5: empty
- `cp2-39` [needs_clarification] gold ranks {}, refused=False
  - Можно поменять?
  - top-5: exchange-size:0.431, delivery-address-change:0.376, exchange-defect:0.376, wrong-item:0.311, account-change-phone:0.260
- `cp2-42` [no_answer_order] gold ranks {}, refused=False
  - Когда курьер привезёт именно заказ TEST-107? Нужна точная дата.
  - top-5: delivery-terms:0.419, return-how:0.218, delivery-cost:0.270, damaged-parcel:0.195, missing-item:0.266
