# Retrieval eval: testset.jsonl

Run 2026-12-21T10:52:36+00:00, commit `15cdabdc1d4cdabe16578ff5a50bedd2d70e6f88-dirty`, 43 questions (37 answerable), KB 50 chunks, threshold 0.4, K=3.

## Ranking (answerable questions)

| mode | pass (rule) | hit@1 | pass@5 | recall@3 | MRR@10 |
|---|---|---|---|---|---|
| hybrid | 0.811 (30/37, CI95 0.66–0.91) | 0.892 | 0.811 | 0.851 | 0.892 |
| hybrid_no_cut | 0.973 (36/37, CI95 0.86–0.99) | 0.946 | 0.973 | 0.973 | 0.964 |
| dense | 1.000 (37/37, CI95 0.91–1.00) | 0.946 | 1.000 | 1.000 | 0.973 |
| bm25 | 0.865 (32/37, CI95 0.72–0.94) | 0.784 | 0.946 | 0.905 | 0.859 |

## Paired comparison with the component (same questions)

| pair | n | pass: only base / only other | sign test p | MRR diff | randomization p |
|---|---|---|---|---|---|
| hybrid vs hybrid_no_cut | 37 | 1 / 7 | 0.0703 | -0.072 | 0.1907 |
| hybrid vs dense | 37 | 0 / 7 | 0.0156 | -0.081 | 0.2496 |
| hybrid vs bm25 | 37 | 4 / 6 | 0.7539 | +0.033 | 0.5917 |

## Pass by category (hybrid)

| category | pass |
|---|---|
| colloquial | 0.571 (4/7, CI95 0.25–0.84) |
| direct | 0.944 (17/18, CI95 0.74–0.99) |
| multi | 0.625 (5/8, CI95 0.31–0.86) |
| typo | 1.000 (4/4, CI95 0.51–1.00) |

## Refusal (empty result or max dense cosine in top-3 below threshold)

| mode | correct refusal | false refusal | end-to-end pass | AUROC max score | AUROC gap |
|---|---|---|---|---|---|
| hybrid | 0.667 (4/6, CI95 0.30–0.90) | 0.108 (4/37, CI95 0.04–0.25) | 0.791 (34/43, CI95 0.65–0.89) | 0.919 | 0.748 |
| hybrid_no_cut | 0.667 (4/6, CI95 0.30–0.90) | 0.135 (5/37, CI95 0.06–0.28) | 0.837 (36/43, CI95 0.70–0.92) | 0.941 | 0.73 |
| dense | 0.667 (4/6, CI95 0.30–0.90) | 0.108 (4/37, CI95 0.04–0.25) | 0.860 (37/43, CI95 0.73–0.93) | 0.955 | 0.761 |

Refused by category (hybrid):

| category | refused |
|---|---|
| needs_clarification | 0/1 |
| no_answer_catalog | 1/1 |
| no_answer_instruction | 1/1 |
| no_answer_order | 1/2 |
| no_answer_other_topic | 1/1 |

Threshold sweep (hybrid):

| threshold | correct refusal | false refusal | end-to-end |
|---|---|---|---|
| 0.20 | 4/6 | 4/37 | 34/43 |
| 0.25 | 4/6 | 4/37 | 34/43 |
| 0.30 | 4/6 | 4/37 | 34/43 |
| 0.35 | 4/6 | 4/37 | 34/43 |
| 0.40 | 4/6 | 4/37 | 34/43 |
| 0.45 | 6/6 | 6/37 | 35/43 |
| 0.50 | 6/6 | 9/37 | 34/43 |
| 0.55 | 6/6 | 15/37 | 28/43 |
| 0.60 | 6/6 | 25/37 | 18/43 |
| 0.65 | 6/6 | 31/37 | 12/43 |
| 0.70 | 6/6 | 34/37 | 9/43 |
| 0.75 | 6/6 | 37/37 | 6/43 |
| 0.80 | 6/6 | 37/37 | 6/43 |

## Failures (hybrid): 9

- `cp2-08` [direct] gold ranks {'non-returnable': None}, refused=True
  - Можно вернуть вскрытую косметику, если с ней всё в порядке?
  - top-3: empty
- `cp2-18` [colloquial] gold ranks {'pickup-other-person': None}, refused=True
  - За покупкой вместо меня зайдёт знакомый. Что ему нужно назвать на выдаче?
  - top-3: empty
- `cp2-20` [colloquial] gold ranks {'support-first-line-limits': None}, refused=True
  - Чат поддержки сам согласует возврат 3500 рублей или надо передавать старшему?
  - top-3: empty
- `cp2-23` [colloquial] gold ranks {'wrong-item': None}, refused=True
  - Заказывал синий свитер, а прислали красный. Как это оформить и кто оплачивает обратную доставку?
  - top-3: empty
- `cp2-28` [multi] gold ranks {'lost-compensation': None, 'plus-refund': 1}, refused=False
  - Перевозчик подтвердил утрату. Что компенсируют за посылку и вернут ли плату за «Плюс», если я отключаю его через 4 дня после списания?
  - top-3: plus-refund:0.431
- `cp2-29` [multi] gold ranks {'plus-cancel': None, 'plus-refund': 1}, refused=False
  - Где отключить «Плюс» и можно ли вернуть последнее списание, если прошло ровно 7 дней?
  - top-3: plus-refund:0.450
- `cp2-34` [multi] gold ranks {'electronics-complex-return': 1, 'return-defect': None}, refused=False
  - Можно ли вернуть исправный ноутбук, а если обнаружится существенный недостаток, что приложить к заявке?
  - top-3: electronics-complex-return:0.481
- `cp2-39` [needs_clarification] gold ranks {}, refused=False
  - Можно поменять?
  - top-3: exchange-size:0.431
- `cp2-42` [no_answer_order] gold ranks {}, refused=False
  - Когда курьер привезёт именно заказ TEST-107? Нужна точная дата.
  - top-3: delivery-terms:0.419
